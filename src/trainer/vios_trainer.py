# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VIOS Trainer — Visually-Aware On-Policy Self-Distillation.

Extends transformers.Trainer with a JSD self-distillation loss between
student and teacher distributions, plus a gap-gated vision-removal
contrastive objective. Supports DeepSpeed ZeRO-3 and vLLM generation.

Model-specific behavior (Qwen2.5-VL vs InternVL2.5) lives in the adapter
passed at construction — see src/models/.
"""

import copy
import logging
import os
import re
from collections import defaultdict
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoProcessor,
    Trainer,
    TrainerCallback,
)

from trl.models import prepare_deepspeed
from trl.import_utils import is_vllm_available
from trl.trainer.utils import disable_dropout_in_model

from train import VIOSConfig

from rouge_score import rouge_scorer

from utils.efficiency_metrics import count_params
from utils.jsd_loss import generalized_jsd_loss, fused_lm_head_jsd_loss

if is_vllm_available():
    from vllm import SamplingParams
    from trl.generation.vllm_generation import VLLMGeneration


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _extract_answer(text: str) -> Optional[str]:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else None


def _check_think_format(text: str) -> bool:
    return bool(re.search(r"<think>.*?</think>", text, re.DOTALL))


def _check_answer_format(text: str) -> bool:
    return bool(re.search(r"<answer>.*?</answer>", text, re.DOTALL))


def _check_format(text: str) -> bool:
    return _check_think_format(text) and _check_answer_format(text)


def _normalize_number(num_str: str) -> Optional[float]:
    try:
        num_str = num_str.replace(',', '')
        return float(num_str)
    except Exception:
        return None


def _wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    m = len(ref_words)
    n = len(hyp_words)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[m][n] / max(1, m)


def _compute_rouge_score(reference: str, hypothesis: str) -> float:
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3


def _compute_accuracy(completion: str, ground_truth: str, problem_type: str) -> float:
    try:
        output_ans = _extract_answer(completion)
        gt_ans = _extract_answer(ground_truth) if "<answer>" in ground_truth else ground_truth
        if output_ans is None or gt_ans is None:
            return 0.0

        if problem_type == "multiple choice":
            return 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
        elif problem_type == "numerical":
            gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
            out_has_decimal = ("." in output_ans) or ("," in output_ans)
            if gt_has_decimal != out_has_decimal:
                return 0.0
            gt_number = _normalize_number(gt_ans)
            out_number = _normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            return 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
        elif problem_type == "OCR":
            error_rate = _wer(gt_ans, output_ans)
            return max(0.0, min(1.0, 1 - error_rate))
        elif problem_type == "free-form":
            score = _compute_rouge_score(gt_ans, output_ans)
            return max(0.0, min(1.0, score))
        elif problem_type == "regression":
            gt_number = _normalize_number(gt_ans)
            out_number = _normalize_number(output_ans)
            if gt_number is None or out_number is None:
                return 0.0
            rel_diff = (abs(out_number - gt_number) + 1e-9) / (abs(gt_number) + 1e-9)
            rel_diff = min(1.0, max(0.0, rel_diff))
            return 1 - rel_diff
        else:
            return 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class VIOSTrainer(Trainer):
    """Trainer for Visually-Aware On-Policy Self-Distillation.

    Extends transformers.Trainer. Replaces the standard supervised loss
    with a JSD self-distillation loss between student and teacher
    distributions, optionally gated/augmented by a vision-removal
    contrastive objective.

    Vision processing and prompt templates are inline; model-family
    specifics are delegated to the ``adapter``.
    """

    def __init__(
        self,
        model: str,
        args: VIOSConfig,
        script_args,
        adapter,
        train_dataset: Dataset,
        callbacks: list[TrainerCallback],
        dataset_path: str,
    ):
        self.adapter = adapter
        self.dataset_path = os.path.abspath(dataset_path)

        # Model loading
        model_id = model
        model = self.adapter.model_cls.from_pretrained(model_id)

        # Disable dropout (prevents noisy JSD from stochastic forward passes)
        disable_dropout_in_model(model)

        # Teacher: a separate frozen copy of the base model, EMA-updated from
        # the student (ema_teacher=True, constant momentum) or kept fixed.
        self._ema_teacher = script_args.ema_teacher
        self._ema_momentum = script_args.ema_momentum
        self._ema_last_global_step = -1

        self._teacher_model = self.adapter.model_cls.from_pretrained(model_id)
        self._teacher_model.eval()
        for param in self._teacher_model.parameters():
            param.requires_grad = False

        # Processor
        processing_class = AutoProcessor.from_pretrained(model_id)
        processing_class.pad_token_id = processing_class.tokenizer.pad_token_id
        processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
        self.adapter.configure_processor(processing_class)

        # Data collator (no-op)
        def data_collator(features):
            return features

        # Training parameters
        self.max_completion_length = args.max_completion_length

        # Generation parameters
        self.temperature = script_args.temperature
        self.top_p = script_args.top_p
        self.top_k = script_args.top_k
        self.beta = args.beta

        # Vision-removal contrastive config
        self.contrastive_weight = script_args.contrastive_weight
        self.gate = script_args.gate

        # vLLM config
        self._vllm_gpu_memory_utilization = script_args.vllm_gpu_memory_utilization
        self._last_loaded_step = -1

        # Metrics accumulator
        self._metrics = defaultdict(list)

        # Efficiency logging (token counters for offline FLOPs computation)
        self.log_efficiency_metrics = script_args.log_efficiency_metrics
        self._logged_param_counts = False

        if args.per_device_train_batch_size > 1 and not args.gradient_checkpointing:
            raise ValueError(
                f"per_device_train_batch_size={args.per_device_train_batch_size} without "
                f"gradient_checkpointing will OOM. Either set per_device_train_batch_size=1 "
                f"or enable --gradient_checkpointing."
            )

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
        )

        # Gradient accumulation requires scaled loss
        self.model_accepts_loss_kwargs = False

        # Prepare teacher model (requires self.accelerator from super().__init__)
        if self.is_deepspeed_enabled:
            self._teacher_model = prepare_deepspeed(
                self._teacher_model, self.accelerator
            )
        else:
            self._teacher_model = self.accelerator.prepare_model(
                self._teacher_model, evaluation_mode=True
            )

        # vLLM generation (TRL 0.29 colocate mode)
        # We use VLLMGeneration for engine init, sleep mode, and weight sync,
        # but bypass its generate() method to pass multi_modal_data directly
        # to the underlying vLLM engine.
        self.vllm_generation = VLLMGeneration(
            model=self.model,
            accelerator=self.accelerator,
            is_fsdp_enabled=self.is_fsdp_enabled,
            processing_class=self.processing_class,
            mode="colocate",
            gpu_memory_utilization=self._vllm_gpu_memory_utilization,
            enable_sleep_mode=True,
            max_completion_length=self.max_completion_length,
            temperature=self.temperature,
            top_p=self.top_p,
            **self.adapter.vllm_extra_kwargs,
        )
        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_tokens=self.max_completion_length,
        )

        if self.log_efficiency_metrics:
            # Cache non-embedding param counts for offline FLOPs computation.
            # Logged once via wandb config on the first compute_loss call.
            self._n_llm_params, self._n_vit_params = count_params(
                self.accelerator.unwrap_model(self.model)
            )

    # ------------------------------------------------------------------
    # Teacher helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _ema_update(self):
        """Update EMA teacher from student weights (operates on ds_tensor shards)."""
        momentum = self._ema_momentum
        student_model = self.accelerator.unwrap_model(self.model)
        ema_model = self._teacher_model.module if hasattr(self._teacher_model, 'module') else self._teacher_model
        for ema_p, student_p in zip(ema_model.parameters(), student_model.parameters()):
            if hasattr(ema_p, 'ds_tensor'):
                ema_p.ds_tensor.data.mul_(momentum).add_(student_p.ds_tensor.data, alpha=1.0 - momentum)
            else:
                ema_p.data.mul_(momentum).add_(student_p.data, alpha=1.0 - momentum)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _vllm_generate(self, prompt_texts, data_types, mm_datas):
        """Sync student weights and generate completions for a batch via vLLM.

        Args:
            prompt_texts: List of B chat-templated prompt strings.
            data_types: List of B 'image' or 'video' strings.
            mm_datas: List of B processed image or video inputs.

        Returns:
            (completion_ids_list, completion_texts): list of B 1D tensors
            (variable length), and list of B decoded strings.
        """
        # Sync weights (once for the batch)
        if self.state.global_step != self._last_loaded_step:
            self.vllm_generation.sync_weights()
            self._last_loaded_step = self.state.global_step

        multimodal_inputs = [
            {
                "prompt": text,
                "multi_modal_data": {dtype: mm},
            }
            for text, dtype, mm in zip(prompt_texts, data_types, mm_datas)
        ]

        if self.vllm_generation.enable_sleep_mode:
            self.vllm_generation.llm.wake_up(tags=["kv_cache"])

        outputs = self.vllm_generation.llm.generate(
            multimodal_inputs,
            sampling_params=self.sampling_params,
            use_tqdm=False,
        )

        if self.log_efficiency_metrics:
            # Efficiency metrics: vLLM prefill (per-prompt) and decode (per-generation).
            # Visual tokens for prefill are logged separately from compute_loss using
            # pixel_values from _tokenize_prompt_batch — vLLM uses the same media.
            prefill_llm_tokens = sum(len(o.prompt_token_ids) for o in outputs)
            decode_llm_tokens = sum(
                len(out.token_ids) for o in outputs for out in o.outputs
            )
            self._log_metric_sum("tokens/vllm_prefill_llm", prefill_llm_tokens)
            self._log_metric_sum("tokens/vllm_decode_llm", decode_llm_tokens)

        if self.vllm_generation.enable_sleep_mode:
            self.vllm_generation.llm.sleep(level=2)

        completion_ids_list = []
        completion_texts = []
        for output in outputs:
            ids = torch.tensor(
                output.outputs[0].token_ids,
                dtype=torch.long,
                device=self.accelerator.device,
            )
            completion_ids_list.append(ids)
            completion_texts.append(
                self.processing_class.decode(ids, skip_special_tokens=True)
            )

        return completion_ids_list, completion_texts

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def _log_metric(self, key, value):
        """Gather a scalar across ranks and append to metrics buffer.

        Args:
            key: Metric name.
            value: A scalar tensor, float, or int. Non-tensors are converted
                   to a float tensor on the accelerator device.
        """
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(float(value), device=self.accelerator.device)
        self._metrics[key].append(
            self.accelerator.gather_for_metrics(value).mean().item()
        )

    def _log_metric_sum(self, key, value):
        """Sum a per-rank scalar across ranks and append to metrics buffer.

        Used for additive quantities (token counts, sample counts) where the
        cross-rank sum is the meaningful aggregate. The offline FLOPs script
        treats these values as per-microbatch sums-across-ranks; multiply by
        gradient_accumulation_steps to get per-optimizer-step totals.
        """
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(float(value), device=self.accelerator.device)
        self._metrics[key].append(
            self.accelerator.gather_for_metrics(value).sum().item()
        )

    @staticmethod
    def _vit_token_count(prompt_inputs) -> int:
        """Number of patches passed through the ViT for this forward call.

        Sums the leading dimension of pixel_values and pixel_values_videos.
        Includes any dummy patches injected for modality balancing — those
        are real ViT FLOPs.
        """
        total = 0
        for key in ("pixel_values", "pixel_values_videos"):
            pv = prompt_inputs.get(key)
            if pv is not None:
                total += pv.shape[0]
        return total

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _remove_none_from_data(data):
        """Remove None-valued keys from message content dicts."""
        for entry in data:
            if "content" in entry and isinstance(entry["content"], list):
                for sub_entry in entry["content"]:
                    if isinstance(sub_entry, dict):
                        keys_to_remove = [k for k, v in sub_entry.items() if v is None]
                        for k in keys_to_remove:
                            del sub_entry[k]
        return data

    def _prepare_msgs(self, raw_msgs, data_type, media_path):
        """Deep copy messages, remove None values, and attach media path.

        Media lives in the user turn (the last message; msgs[0] may be a
        system turn).
        """
        msgs = copy.deepcopy(raw_msgs)
        msgs = self._remove_none_from_data(msgs)
        if data_type == 'image':
            msgs[-1]['content'][0]['image'] = media_path
        elif data_type == 'video':
            msgs[-1]['content'][0]['video'] = media_path
        return msgs

    def _tokenize_prompt_batch(self, msgs_list, image_inputs_list, video_inputs_list):
        """Tokenize a batch of prompts with left-padding.

        Args:
            msgs_list: List of B message dicts.
            image_inputs_list: List of B image inputs (or None).
            video_inputs_list: List of B video inputs (or None).

        Returns:
            (prompt_texts, prompt_inputs): list of B strings, and dict with
            [B, P_max] tensors (input_ids, attention_mask, vision kwargs).
        """
        prompt_texts = [
            self.processing_class.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            for msgs in msgs_list
        ]

        # Flatten images and videos in order (example 0 first, then 1, etc.)
        flat_images = []
        flat_videos = []
        for imgs in image_inputs_list:
            if imgs:
                flat_images.extend(imgs)
        for vids in video_inputs_list:
            if vids:
                flat_videos.extend(vids)

        processor_kwargs = dict(
            text=prompt_texts,
            images=flat_images or None,
            videos=flat_videos or None,
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
        if self.adapter.add_special_tokens is not None:
            processor_kwargs["add_special_tokens"] = self.adapter.add_special_tokens

        prompt_inputs = self.processing_class(**processor_kwargs)
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_inputs = self.adapter.postprocess_prompt_inputs(
            prompt_inputs, self.processing_class
        )

        return prompt_texts, prompt_inputs

    def _pad_completions(self, completion_ids_list):
        """Right-pad variable-length completion tensors to uniform length.

        With adapter.global_max_completion_padding, the padded length is the
        GLOBAL max across all ranks so every rank runs the same number of
        chunked lm_head invocations downstream (otherwise per-chunk ZeRO-3
        allgathers diverge and NCCL hangs).

        Args:
            completion_ids_list: List of B 1D tensors (variable length).

        Returns:
            (padded_ids, mask, lengths): [B, C_max] padded ids, [B, C_max] int
            mask, and list of B original lengths.
        """
        lengths = [ids.size(0) for ids in completion_ids_list]
        max_len = max(lengths)
        B = len(completion_ids_list)
        device = self.accelerator.device

        if self.adapter.global_max_completion_padding:
            # Reduce to a global max across ranks to keep the chunked lm_head
            # iteration count consistent everywhere.
            max_t = torch.tensor([max_len], device=device, dtype=torch.long)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(max_t, op=torch.distributed.ReduceOp.MAX)
            max_len = int(max_t.item())

        pad_id = self.processing_class.pad_token_id
        padded_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros(B, max_len, dtype=torch.int, device=device)
        for j, ids in enumerate(completion_ids_list):
            padded_ids[j, :ids.size(0)] = ids
            mask[j, :ids.size(0)] = 1

        return padded_ids, mask, lengths

    def _forward_pass(self, model, prompt_inputs, completion_ids, completion_mask):
        """Construct full sequence, run forward pass, and return the outputs at
        the completion-predicting positions [P-1, P+C-1).

        Non-fused path (adapter.fused_loss=False): materializes full-sequence
        logits and returns the completion slice, shaped [B, C, V].

        Fused path (adapter.fused_loss=True): calls only the backbone
        (model.model) and returns hidden states, shaped [B, C, hidden]. The
        lm_head is applied later, chunk by chunk, in fused_lm_head_jsd_loss.
        """
        prompt_ids = prompt_inputs.pop("input_ids")
        prompt_mask = prompt_inputs.pop("attention_mask")
        prompt_len = prompt_ids.size(1)
        completion_len = completion_ids.size(1)

        full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        full_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        unwrapped = self.accelerator.unwrap_model(model)
        self.adapter.prepare_forward(
            prompt_inputs, completion_len, self.accelerator.device, unwrapped
        )

        if not self.adapter.fused_loss:
            output = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False, **prompt_inputs)

            # logits[t] predicts token[t+1], so logits[P-1 : P+C-1] predicts completion tokens
            return output.logits[:, prompt_len - 1 : prompt_len + completion_len - 1, :]

        # logits[t] predicts token[t+1], so positions P-1..P+C-2 predict
        # the C completion tokens.
        completion_positions = torch.arange(
            prompt_len - 1, prompt_len + completion_len - 1,
            device=self.accelerator.device,
        )

        # Run the backbone without the lm_head.
        base_outputs = unwrapped.model(
            input_ids=full_ids,
            attention_mask=full_mask,
            use_cache=False,
            **prompt_inputs,
        )
        hidden_states = base_outputs[0]                             # [B, full_seq, hidden]
        return hidden_states.index_select(1, completion_positions)  # [B, comp_len, hidden]

    # ------------------------------------------------------------------
    # Trainer overrides
    # ------------------------------------------------------------------

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs

    # ------------------------------------------------------------------
    # Core training logic
    # ------------------------------------------------------------------

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The VIOS Trainer does not support returning outputs")

        # EMA update: once per optimizer step (global_step only changes after optimizer.step)
        if self._ema_teacher and self.state.global_step != self._ema_last_global_step:
            self._ema_update()
            self._ema_last_global_step = self.state.global_step

        # First-call: record non-embedding param counts as wandb config so the
        # offline FLOPs script can read them once per run.
        if self.log_efficiency_metrics and not self._logged_param_counts:
            if self.accelerator.is_main_process:
                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.config.update(
                            {
                                "n_llm_params": self._n_llm_params,
                                "n_vit_params": self._n_vit_params,
                            },
                            allow_val_change=True,
                        )
                except ImportError:
                    pass
            self._logged_param_counts = True

        device = self.accelerator.device
        batch_size = len(inputs)

        # ===== Phase 1: Per-example media loading (loop) =====
        data_types = []
        media_paths = []
        student_msgs_list = []
        teacher_msgs_list = []
        image_inputs_list = []
        video_inputs_list = []
        mm_datas = []
        student_texts = []

        for example in inputs:
            data_type = example['data_type']
            media_path = os.path.join(self.dataset_path, example['path'].removeprefix('./'))

            student_msgs = self._prepare_msgs(example["prompt"], data_type, media_path)
            image_inputs, video_inputs, mm_data = self.adapter.load_media(
                data_type, media_path, student_msgs
            )

            student_text = self.processing_class.apply_chat_template(
                student_msgs, tokenize=False, add_generation_prompt=True
            )

            data_types.append(data_type)
            media_paths.append(media_path)
            student_msgs_list.append(student_msgs)
            image_inputs_list.append(image_inputs)
            video_inputs_list.append(video_inputs)
            mm_datas.append(mm_data)
            student_texts.append(student_text)

        # ===== Phase 2: Teacher prompt processing =====
        for i, example in enumerate(inputs):
            teacher_msgs = self._prepare_msgs(
                example["teacher_prompt"], data_types[i], media_paths[i]
            )
            teacher_msgs_list.append(teacher_msgs)

        # ===== Phase 3: Batched vLLM generation =====
        completion_ids_list, completion_texts = self._vllm_generate(
            student_texts, data_types, mm_datas
        )

        # ===== Phase 4: Batched forward passes =====
        from utils.contrastive import (
            compute_contrastive_loss,
            create_no_vision_msgs,
        )

        teacher_model = self._teacher_model

        completion_lens = [ids.size(0) for ids in completion_ids_list]

        # Pad completions for the whole batch
        all_comp_ids, all_comp_mask, _ = self._pad_completions(completion_ids_list)

        # --- Phase 4a: Student forward pass (with gradients) ---
        _, student_prompt_inputs = self._tokenize_prompt_batch(
            student_msgs_list, image_inputs_list, video_inputs_list
        )
        student_prompt_lens = student_prompt_inputs["attention_mask"].sum(dim=1).tolist()

        if self.log_efficiency_metrics:
            # Token counts for offline FLOPs computation. Logged before _forward_pass
            # because that method pops input_ids and attention_mask from the dict.
            student_visual_tokens = self._vit_token_count(student_prompt_inputs)
            self._log_metric_sum(
                "tokens/student_fwdbwd_llm",
                student_prompt_inputs["attention_mask"].sum() + all_comp_mask.sum(),
            )
            self._log_metric_sum("tokens/student_fwdbwd_vit", student_visual_tokens)
            # vLLM ran on the same media: 1 prefill ViT pass per generate() call.
            self._log_metric_sum("tokens/vllm_prefill_vit", student_visual_tokens)

        student_logits = None
        student_hidden = None
        student_lm_head = None
        if self.adapter.fused_loss:
            # Return hidden states only — full [B, C, V] logits are never
            # materialized for the student. lm_head application is fused into
            # the JSD computation chunk-by-chunk via fused_lm_head_jsd_loss.
            student_hidden = self._forward_pass(
                model, student_prompt_inputs, all_comp_ids, all_comp_mask
            )
            student_lm_head = self.accelerator.unwrap_model(model).lm_head
        else:
            student_logits = self._forward_pass(
                model, student_prompt_inputs, all_comp_ids, all_comp_mask
            )

        # --- Phase 4b: Prepare contrastive data ---
        # Contrastive messages (vision stripped)
        contrastive_msgs_list = None
        if self.contrastive_weight > 0:
            contrastive_msgs_list = [
                create_no_vision_msgs(m) for m in student_msgs_list
            ]

        # Teacher no-vision: for the gap-gate JSD
        teacher_no_vision_msgs_list = None
        if self.contrastive_weight > 0 and self.gate:
            teacher_no_vision_msgs_list = [
                create_no_vision_msgs(m) for m in teacher_msgs_list
            ]

        teacher_logits = None
        teacher_hidden = None
        teacher_lm_head = None
        teacher_no_vision_logits = None
        precomputed_d_teacher = None

        if not self.adapter.fused_loss:
            # --- Phase 4c: Batched teacher forward pass (no grad) ---
            # Merge teacher + teacher_no_vision into one forward call.
            teacher_batch_msgs = list(teacher_msgs_list)
            teacher_batch_images = list(image_inputs_list)
            teacher_batch_videos = list(video_inputs_list)
            teacher_batch_slices = {"teacher": slice(0, batch_size)}
            offset = batch_size

            if teacher_no_vision_msgs_list is not None:
                teacher_batch_msgs.extend(teacher_no_vision_msgs_list)
                teacher_batch_images.extend([None] * batch_size)
                teacher_batch_videos.extend([None] * batch_size)
                teacher_batch_slices["teacher_no_vision"] = slice(offset, offset + batch_size)
                offset += batch_size

            _, merged_teacher_inputs = self._tokenize_prompt_batch(
                teacher_batch_msgs, teacher_batch_images, teacher_batch_videos
            )
            teacher_prompt_lens = merged_teacher_inputs["attention_mask"][:batch_size].sum(dim=1).tolist()

            n_teacher_groups = len(teacher_batch_slices)
            teacher_comp_ids = all_comp_ids.repeat(n_teacher_groups, 1)
            teacher_comp_mask = all_comp_mask.repeat(n_teacher_groups, 1)

            if self.log_efficiency_metrics:
                self._log_metric_sum(
                    "tokens/teacher_fwd_llm",
                    merged_teacher_inputs["attention_mask"].sum() + teacher_comp_mask.sum(),
                )
                self._log_metric_sum(
                    "tokens/teacher_fwd_vit", self._vit_token_count(merged_teacher_inputs)
                )

            with torch.no_grad():
                merged_teacher_logits = self._forward_pass(
                    teacher_model, merged_teacher_inputs, teacher_comp_ids, teacher_comp_mask
                )

            teacher_logits = merged_teacher_logits[teacher_batch_slices["teacher"]].contiguous()
            teacher_no_vision_logits = (
                merged_teacher_logits[teacher_batch_slices["teacher_no_vision"]].contiguous()
                if "teacher_no_vision" in teacher_batch_slices else None
            )
            del merged_teacher_logits
        else:
            # --- Phase 4c (fused): Teacher forward passes (no grad), one per group ---
            # Groups run SEQUENTIALLY, not merged into one batched call: at
            # C=8192 a merged [2*B, P+C] forward OOMs on batches that draw
            # near-max-length completions (the transient per-layer activations
            # scale with total tokens, and the student's checkpointed graph is
            # held alive throughout). Sequential group forwards halve the peak,
            # and each group pads to its own prompt max (no-vision prompts are
            # far shorter than video prompts). ZeRO-3 stays in sync: every rank
            # runs the same group sequence, media presence is uniform per group.
            teacher_groups = [("teacher", teacher_msgs_list, image_inputs_list, video_inputs_list)]
            if teacher_no_vision_msgs_list is not None:
                teacher_groups.append(
                    ("teacher_no_vision", teacher_no_vision_msgs_list,
                     [None] * batch_size, [None] * batch_size)
                )

            teacher_fwd_llm_tokens = 0
            teacher_fwd_vit_tokens = 0

            # Hidden states only — at C=8192 the [B, C, V] logits would be 40+ GB.
            # Hidden is [B, C, hidden]; the lm_head is applied per chunk inside
            # the downstream fused JSD calls.
            teacher_group_hidden = {}
            for name, g_msgs, g_images, g_videos in teacher_groups:
                _, g_inputs = self._tokenize_prompt_batch(g_msgs, g_images, g_videos)
                if name == "teacher":
                    teacher_prompt_lens = g_inputs["attention_mask"].sum(dim=1).tolist()
                if self.log_efficiency_metrics:
                    teacher_fwd_llm_tokens += (
                        g_inputs["attention_mask"].sum() + all_comp_mask.sum()
                    )
                    teacher_fwd_vit_tokens += self._vit_token_count(g_inputs)
                with torch.no_grad():
                    teacher_group_hidden[name] = self._forward_pass(
                        teacher_model, g_inputs, all_comp_ids, all_comp_mask
                    )

            if self.log_efficiency_metrics:
                self._log_metric_sum("tokens/teacher_fwd_llm", teacher_fwd_llm_tokens)
                self._log_metric_sum("tokens/teacher_fwd_vit", teacher_fwd_vit_tokens)

            teacher_lm_head = self.accelerator.unwrap_model(teacher_model).lm_head

            # ----- Eager gate-side d_teacher -----
            # The gap gate's teacher-side JSD only needs (teacher,
            # teacher_no_vision). Compute it now via fused JSD with the
            # teacher's lm_head applied chunk-by-chunk. Avoids ever
            # materializing the [B, C, V] teacher no-vision logits.
            if "teacher_no_vision" in teacher_group_hidden:
                with torch.no_grad():
                    precomputed_d_teacher = fused_lm_head_jsd_loss(
                        hidden_a=teacher_group_hidden["teacher"],
                        hidden_b=teacher_group_hidden["teacher_no_vision"],
                        mask=all_comp_mask,
                        lm_head_a=teacher_lm_head,
                        lm_head_b=teacher_lm_head,
                        beta=self.beta,
                        temperature=self.temperature,
                    )

            teacher_hidden = teacher_group_hidden["teacher"]
            # Free non-teacher group hiddens (teacher_hidden keeps its reference).
            del teacher_group_hidden
            torch.cuda.empty_cache()

        # --- Phase 4d: Student no-vision forward pass (no grad) ---
        contrastive_logits = None
        contrastive_hidden = None
        if contrastive_msgs_list is not None:
            _, contrastive_inputs = self._tokenize_prompt_batch(
                contrastive_msgs_list, [None] * batch_size, [None] * batch_size
            )

            if self.log_efficiency_metrics:
                self._log_metric_sum(
                    "tokens/contra_fwd_llm",
                    contrastive_inputs["attention_mask"].sum() + all_comp_mask.sum(),
                )
                self._log_metric_sum(
                    "tokens/contra_fwd_vit", self._vit_token_count(contrastive_inputs)
                )

            with torch.no_grad():
                if self.adapter.fused_loss:
                    # Hidden output [B, C, hidden] — much smaller than logits;
                    # downstream JSD applies the lm_head per chunk.
                    contrastive_hidden = self._forward_pass(
                        model, contrastive_inputs, all_comp_ids, all_comp_mask
                    )
                else:
                    contrastive_logits = self._forward_pass(
                        model, contrastive_inputs, all_comp_ids, all_comp_mask
                    )

        # ===== Phase 5a: Main JSD loss =====
        if self.adapter.fused_loss:
            # Fully fused: both sides apply their lm_head per chunk inside
            # torch.utils.checkpoint, so neither full [B, C, V] tensor is ever
            # materialized. Numerically equivalent to JSD(student_lm_head(
            # student_hidden), teacher_lm_head(teacher_hidden)).
            jsd_per_pos = fused_lm_head_jsd_loss(
                hidden_a=student_hidden,
                hidden_b=teacher_hidden,
                mask=all_comp_mask,
                lm_head_a=student_lm_head,
                lm_head_b=teacher_lm_head,
                beta=self.beta,
                temperature=self.temperature,
            )
        else:
            jsd_per_pos = generalized_jsd_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                mask=all_comp_mask,
                beta=self.beta,
                temperature=self.temperature,
            )
        torch.cuda.empty_cache()

        # ===== Phase 5b: Vision-removal contrastive loss =====
        total_contrastive_loss = torch.tensor(0.0, device=device)
        contrastive_gate = None

        contrastive_input = contrastive_hidden if self.adapter.fused_loss else contrastive_logits
        if self.contrastive_weight > 0 and contrastive_input is not None:
            contra_loss, gate_values = compute_contrastive_loss(
                student_hidden if self.adapter.fused_loss else student_logits,
                contrastive_input,
                all_comp_mask,
                gate=self.gate,
                beta=self.beta,
                temperature=self.temperature,
                teacher_logits=teacher_hidden if self.adapter.fused_loss else teacher_logits,
                gate_contrastive_logits=teacher_no_vision_logits,
                precomputed_d_teacher=precomputed_d_teacher,
                student_lm_head=student_lm_head,
            )
            contrastive_gate = gate_values

            total_contrastive_loss = total_contrastive_loss + self.contrastive_weight * contra_loss
            self._log_metric("contra/loss", contra_loss.detach())

            # Free contrastive tensors
            del contrastive_logits, contrastive_hidden, teacher_no_vision_logits

        # ===== Phase 5c: Combine main + contrastive loss =====
        gated_jsd = jsd_per_pos * contrastive_gate if contrastive_gate is not None else jsd_per_pos
        per_example_loss = gated_jsd.sum(dim=1) / all_comp_mask.sum(dim=1).clamp(min=1)
        if contrastive_gate is not None:
            masked_gate_mean = (contrastive_gate * all_comp_mask).sum() / all_comp_mask.sum().clamp(min=1)
            self._log_metric("gate_mean", masked_gate_mean.detach())

        main_loss_scalar = per_example_loss.sum() / batch_size
        self._log_metric("main_loss", main_loss_scalar.detach())

        loss = main_loss_scalar + total_contrastive_loss

        # ===== Phase 6: Metrics =====
        completion_lengths = torch.tensor(completion_lens, dtype=torch.float, device=device)
        gathered_lengths = self.accelerator.gather_for_metrics(completion_lengths)
        self._metrics["completion_length"].append(gathered_lengths.mean().item())
        self._metrics["max_completion_length"].append(gathered_lengths.max().item())

        if not self.adapter.fused_loss:
            # Entropy (masked mean per example) — full logits are only
            # materialized on the non-fused path.
            comp_mask_f = all_comp_mask.float()
            comp_tokens = comp_mask_f.sum(dim=1).clamp(min=1)
            s_probs = F.softmax(student_logits.detach() / self.temperature, dim=-1)
            t_probs = F.softmax(teacher_logits.detach() / self.temperature, dim=-1)
            s_ent = (-(s_probs * torch.log(s_probs.clamp(min=1e-8))).sum(dim=-1) * comp_mask_f).sum(dim=1) / comp_tokens
            t_ent = (-(t_probs * torch.log(t_probs.clamp(min=1e-8))).sum(dim=-1) * comp_mask_f).sum(dim=1) / comp_tokens
            # T=1 entropy (untempered) — comparable across methods regardless of distillation temperature
            s_probs_t1 = F.softmax(student_logits.detach(), dim=-1)
            s_ent_t1 = (-(s_probs_t1 * torch.log(s_probs_t1.clamp(min=1e-8))).sum(dim=-1) * comp_mask_f).sum(dim=1) / comp_tokens
            del s_probs_t1
            for j in range(batch_size):
                self._log_metric("student_entropy", s_ent[j])
                self._log_metric("teacher_entropy", t_ent[j])
                self._log_metric("student_entropy_t1", s_ent_t1[j])

        # Per-example accuracy and format compliance
        for i in range(batch_size):
            gt = inputs[i].get("solution", inputs[i].get("answer", ""))
            ptype = inputs[i].get("problem_type", "free-form")

            self._log_metric("accuracy", _compute_accuracy(completion_texts[i], gt, ptype))
            self._log_metric("think_compliance", float(_check_think_format(completion_texts[i])))
            self._log_metric("answer_compliance", float(_check_answer_format(completion_texts[i])))
            self._log_metric("format_compliance", float(_check_format(completion_texts[i])))

        # Prompt length metrics (saved before _forward_pass popped input_ids)
        self._log_metric("student_prompt_length", sum(student_prompt_lens) / batch_size)
        self._log_metric("teacher_prompt_length", sum(teacher_prompt_lens) / batch_size)

        if self.log_efficiency_metrics:
            # Per-microbatch sample count, summed across ranks. Multiply by
            # gradient_accumulation_steps in the offline tool to get per-optimizer-step.
            self._log_metric_sum("samples_step", batch_size)

        return loss

    # ------------------------------------------------------------------
    # Checkpointing and logging
    # ------------------------------------------------------------------

    def _save_checkpoint(self, model, trial):
        """Save checkpoint including EMA teacher state."""
        super()._save_checkpoint(model, trial)

        checkpoint_folder = f"checkpoint-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)

        if self._ema_teacher:
            rank = self.accelerator.process_index
            # Save EMA teacher shards (each rank saves its own ZeRO-3 shard)
            ema_dir = os.path.join(output_dir, "ema_teacher")
            os.makedirs(ema_dir, exist_ok=True)
            ema_model = self._teacher_model.module if hasattr(self._teacher_model, 'module') else self._teacher_model
            shard = {name: p.ds_tensor.data.clone() if hasattr(p, 'ds_tensor') else p.data.clone()
                     for name, p in ema_model.named_parameters()}
            torch.save(shard, os.path.join(ema_dir, f"rank_{rank}.pt"))

    def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
        """Override to load EMA teacher state after DeepSpeed checkpoint loading."""
        result = super()._prepare_for_training(max_steps, train_dataloader, resume_from_checkpoint)

        if resume_from_checkpoint is not None and self._ema_teacher:
            # Load EMA teacher shard for this rank
            rank = self.accelerator.process_index
            shard_path = os.path.join(resume_from_checkpoint, "ema_teacher", f"rank_{rank}.pt")
            if os.path.exists(shard_path):
                shard = torch.load(shard_path, map_location=self.accelerator.device)
                ema_model = self._teacher_model.module if hasattr(self._teacher_model, 'module') else self._teacher_model
                for name, param in ema_model.named_parameters():
                    if name not in shard:
                        continue
                    if hasattr(param, 'ds_tensor'):
                        param.ds_tensor.data.copy_(shard[name])
                    else:
                        param.data.copy_(shard[name])
                del shard
                logger.info(f"Loaded EMA teacher shard from {shard_path}")

        return result

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}
        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics.clear()

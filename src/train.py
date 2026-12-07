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

"""VIOS training entrypoint.

Visually-Aware On-Policy Self-Distillation for video reasoning.
Select the model family with --model_family (qwen2.5-vl | internvl2.5);
everything model-specific is handled by the corresponding adapter in
src/models/.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import TrlParser
from trl.trainer.base_config import BaseConfig


class EmptyCacheCallback(TrainerCallback):
    """Release PyTorch's cached CUDA memory after checkpoint saves.

    DeepSpeed ZeRO-3 gathers full model weights to rank 0 during saves.
    After saving, PyTorch holds the freed memory in its cache pool, but
    vLLM's cumem_allocator can't see it. This callback flushes the cache
    so vLLM can reclaim the memory on the next generation step.
    """

    def on_save(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()


class EarlyExitCallback(TrainerCallback):
    """Exit training after a fixed number of steps.

    Use with a large max_steps (e.g. via num_train_epochs) to keep the LR
    schedule near peak, but actually stop early to save time.
    """

    def __init__(self, exit_after_steps: int = 50):
        self.exit_after_steps = exit_after_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.exit_after_steps:
            control.should_training_stop = True


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

@dataclass
class VIOSConfig(BaseConfig):
    """Training configuration for VIOS (extends HF TrainingArguments)."""

    # -- Override defaults from TrainingArguments for fine-tuning --
    learning_rate: float = field(
        default=1e-6,
        metadata={"help": "Initial learning rate for AdamW."},
    )
    remove_unused_columns: Optional[bool] = field(
        default=False,
        metadata={"help": "Must be False to keep custom dataset columns (path, data_type, etc.)."},
    )
    # -- VIOS-specific fields --
    max_completion_length: int = field(
        default=768,
        metadata={"help": "Maximum number of tokens to generate per completion."},
    )
    beta: float = field(
        default=0.5,
        metadata={"help": "JSD mixture weight (0.5 = symmetric)."},
    )


@dataclass
class VIOSScriptArguments:
    """Script arguments for the VIOS training script."""

    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the dataset .json or .jsonl file."},
    )
    dataset_path: str = field(
        default="Video-R1-data",
        metadata={"help": "Root directory containing media files referenced by the dataset"},
    )
    model_family: str = field(
        default="qwen2.5-vl",
        metadata={"help": "Model family: 'qwen2.5-vl' | 'internvl2.5'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image (qwen2.5-vl only)"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image (qwen2.5-vl only)"},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature for generation and both sides of the distillation JSD."},
    )
    top_p: float = field(
        default=0.95,
        metadata={"help": "Top-p sampling for generation"},
    )
    top_k: int = field(
        default=-1,
        metadata={"help": "Top-k sampling for generation (-1 = disabled)"},
    )
    ema_teacher: bool = field(
        default=False,
        metadata={"help": "Use an EMA teacher (constant momentum). Omit to keep the teacher a frozen copy of the base model."},
    )
    ema_momentum: float = field(
        default=0.99,
        metadata={"help": "EMA teacher momentum."},
    )
    # --- Vision-removal contrastive loss ---
    contrastive_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the vision-removal contrastive loss. 0 = disabled."},
    )
    gate: bool = field(
        default=False,
        metadata={"help": "Gate the distillation loss with the gap gate, JSD(teacher, teacher_no_vision) - JSD(student, student_no_vision). Omit for the un-gated subtraction ablation."},
    )
    vllm_gpu_memory_utilization: float = field(
        default=0.7,
        metadata={"help": "GPU memory utilization for vLLM"},
    )
    log_efficiency_metrics: bool = field(
        default=False,
        metadata={"help": "Log per-step token counters for offline FLOPs computation (tools/compute_flops.py). Supported for the qwen2.5-vl family (the published efficiency comparison)."},
    )
    exit_after_steps: int = field(
        default=0,
        metadata={"help": "Exit training after N steps (0 = disabled). Use with large max_steps to keep LR schedule near peak."},
    )


@dataclass
class VIOSModelArguments:
    """Model selection."""

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the base model checkpoint."},
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
)

ANSWER_TEMPLATE = (
    "\nHere is the correct answer to this problem:\n{Answer}\n"
)

TRANSITION_PROMPT = (
    "Now articulate your own step-by-step reasoning that derives the same final answer "
    "to the problem below:\n"
)

FINAL_PROMPT = (
    "Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags."
)

TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
}

STUDENT_TEMPLATE = QUESTION_TEMPLATE + FINAL_PROMPT

TEACHER_TEMPLATE = QUESTION_TEMPLATE + ANSWER_TEMPLATE + TRANSITION_PROMPT + FINAL_PROMPT


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(script_args, training_args, model_args):
    from models import get_adapter

    adapter = get_adapter(
        script_args.model_family,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )

    # Load dataset
    if script_args.dataset_name is None:
        raise ValueError("--dataset_name is required")
    if not script_args.dataset_name.endswith((".json", ".jsonl")):
        raise ValueError(f"--dataset_name must be a .json or .jsonl file, got {script_args.dataset_name!r}")
    dataset = Dataset.from_json(script_args.dataset_name)

    # Format into conversation with student + teacher prompts
    def make_conversation_image_and_video(example):
        if example["problem_type"] == 'multiple choice':
            question = example['problem'] + "Options:\n"
            for op in example["options"]:
                question += op + "\n"
        else:
            question = example['problem']

        # Enrich solution for multiple choice: append option text after answer tags
        solution = example['solution']
        if example['problem_type'] == 'multiple choice' and example.get('options'):
            m = re.search(r'<answer>(.*?)</answer>', solution)
            if m:
                letter = m.group(1).strip()
                for opt in example['options']:
                    if opt.startswith(letter):
                        opt_text = re.sub(r'^[A-Z][).]\s*', '', opt)
                        solution = f"{solution} ({letter}: {opt_text})"
                        break

        type_instruction = TYPE_TEMPLATE[example['problem_type']]

        def build_turns(text):
            user_turn = {
                "role": "user",
                "content": [
                    {"type": example['data_type']},
                    {"type": "text", "text": text},
                ],
            }
            if adapter.system_message is not None:
                return [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": adapter.system_message}],
                    },
                    user_turn,
                ]
            return [user_turn]

        # Student prompt (no answer); teacher prompt with the answer baked in
        student_text = STUDENT_TEMPLATE.format(Question=question) + type_instruction
        teacher_text = (
            TEACHER_TEMPLATE.format(Question=question, Answer=solution)
            + type_instruction
        )

        return {
            "prompt": build_turns(student_text),
            "teacher_prompt": build_turns(teacher_text),
        }

    dataset = dataset.map(make_conversation_image_and_video)

    from trainer import VIOSTrainer

    # Initialize the VIOS trainer
    trainer = VIOSTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        script_args=script_args,
        adapter=adapter,
        train_dataset=dataset,
        callbacks=[EmptyCacheCallback()] + ([EarlyExitCallback(script_args.exit_after_steps)] if script_args.exit_after_steps > 0 else []),
        dataset_path=script_args.dataset_path,
    )

    if training_args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        trainer.train()

    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((VIOSScriptArguments, VIOSConfig, VIOSModelArguments))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)

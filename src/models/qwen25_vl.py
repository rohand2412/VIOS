"""Model adapter for Qwen2.5-VL."""

import torch
from transformers import Qwen2_5_VLForConditionalGeneration

from qwen_vl_utils import process_vision_info


class Qwen25VLAdapter:
    """Qwen2.5-VL-specific handling for the VIOS trainer.

    Vision preprocessing goes through the vendored ``qwen_vl_utils``
    (smart-resize pixel budgets, FPS-capped frame sampling).
    """

    name = "qwen2.5-vl"
    model_cls = Qwen2_5_VLForConditionalGeneration

    # No explicit system turn: Qwen2.5-VL's chat template supplies its own
    # default system prompt.
    system_message = None

    # Full-sequence logits path: the HF forward materializes logits for the
    # whole sequence and the JSD loss consumes [B, C, V] logits directly.
    fused_loss = False

    # Completions pad to the local batch max. Both modalities' ViT code paths
    # run on every rank (see postprocess_prompt_inputs), so forward-call
    # counts already match across ranks.
    global_max_completion_padding = False

    # The chat template output already contains special tokens.
    add_special_tokens = False

    vllm_extra_kwargs = {}

    def __init__(self, max_pixels=None, min_pixels=None):
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels

    def configure_processor(self, processing_class):
        processing_class.image_processor.max_pixels = self.max_pixels
        processing_class.image_processor.min_pixels = self.min_pixels

    def load_media(self, data_type, media_path, msgs):
        """Decode media referenced by the (media-attached) messages.

        Returns:
            (image_inputs, video_inputs, mm_data) where mm_data is what
            vLLM receives as multi_modal_data for this example.
        """
        image_inputs, video_inputs = process_vision_info(msgs)
        mm_data = image_inputs if data_type == 'image' else video_inputs
        return image_inputs, video_inputs, mm_data

    def postprocess_prompt_inputs(self, prompt_inputs, processing_class):
        prompt_inputs.pop("second_per_grid_ts", None)

        # Ensure both pixel_values and pixel_values_videos keys exist.
        # With ZeRO-3, the ViT is called once per modality (image/video) inside
        # model.forward(). If some ranks have only images while others have
        # both, the extra ViT call on mixed ranks triggers allgathers that
        # image-only ranks never participate in -> deadlock. Adding dummy
        # vision tokens in the padding area forces ALL ranks to hit both ViT
        # code paths, keeping allgathers in sync.
        merge_size = 2  # Qwen2.5-VL spatial_merge_size
        n_dummy_patches = merge_size * merge_size  # patches for 1 token
        B = prompt_inputs["input_ids"].size(0)
        device = prompt_inputs["input_ids"].device

        for token_id, pv_key, grid_key, type_id in [
            (processing_class.image_token_id, "pixel_values", "image_grid_thw", 1),
            (processing_class.video_token_id, "pixel_values_videos", "video_grid_thw", 2),
        ]:
            if pv_key in prompt_inputs:
                continue

            # Prepend 1 dummy placeholder token per example (masked out)
            dummy_ids = torch.full(
                (B, 1), token_id, device=device,
                dtype=prompt_inputs["input_ids"].dtype,
            )
            prompt_inputs["input_ids"] = torch.cat(
                [dummy_ids, prompt_inputs["input_ids"]], dim=1
            )
            dummy_attn = torch.zeros(
                (B, 1), device=device,
                dtype=prompt_inputs["attention_mask"].dtype,
            )
            prompt_inputs["attention_mask"] = torch.cat(
                [dummy_attn, prompt_inputs["attention_mask"]], dim=1
            )
            if "mm_token_type_ids" in prompt_inputs:
                dummy_type = torch.full(
                    (B, 1), type_id, device=device,
                    dtype=prompt_inputs["mm_token_type_ids"].dtype,
                )
                prompt_inputs["mm_token_type_ids"] = torch.cat(
                    [dummy_type, prompt_inputs["mm_token_type_ids"]], dim=1
                )

            # Minimal dummy vision data: B items × n_dummy_patches each
            # Infer patch dim and dtype from the existing modality's pixel_values
            existing_pv = prompt_inputs.get("pixel_values", prompt_inputs.get("pixel_values_videos"))
            pv_dtype = existing_pv.dtype if existing_pv is not None else torch.bfloat16
            patch_dim = existing_pv.shape[-1] if existing_pv is not None else 1176
            prompt_inputs[pv_key] = torch.zeros(
                B * n_dummy_patches, patch_dim, device=device, dtype=pv_dtype,
            )
            prompt_inputs[grid_key] = torch.tensor(
                [[1, merge_size, merge_size]] * B, device=device, dtype=torch.long,
            )

        return prompt_inputs

    def prepare_forward(self, prompt_inputs, completion_len, device, unwrapped):
        """Model-specific fixups right before the concatenated forward pass."""
        if "mm_token_type_ids" in prompt_inputs:
            batch = prompt_inputs["mm_token_type_ids"].size(0)
            completion_type_ids = torch.zeros(
                (batch, completion_len), dtype=torch.long, device=device
            )
            prompt_inputs["mm_token_type_ids"] = torch.cat(
                [prompt_inputs["mm_token_type_ids"], completion_type_ids], dim=1
            )

        # Reset the cached mrope deltas from the previous forward
        unwrapped.model.rope_deltas = None

"""Model adapter for InternVL2.5 (8B and 4B, HF-native checkpoints).

Use tools/convert_internvl25_to_hf.py to produce the HF-native
InternVLForConditionalGeneration checkpoints this adapter expects.
"""

import numpy as np
from PIL import Image
from transformers import InternVLForConditionalGeneration

# InternVL2.5's native default system message. The original repo's internvl2_5
# conversation template injects it into every conversation, but the HF-format
# chat template only renders the messages it is given — so we add it explicitly.
SYSTEM_MESSAGE = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"
)

# Frames sampled per video: matches the InternVL authors' training default
# (max_num_frame=32). Each frame is one 448x448 tile = 256 tokens, giving
# ~8.5k-token video prompts — paired with vLLM max_model_length=20480 so
# 8192-token completions fit without clamping.
VIDEO_NUM_FRAMES = 32


def _sample_video_frames(video_path: str, num_segments: int = VIDEO_NUM_FRAMES) -> np.ndarray:
    """Sample frames InternVL-style: middle frame of each uniform segment.

    Mirrors the InternVL repo's get_index(bound=None, sample='middle'). Returns
    a (num_segments, H, W, C) uint8 array; short videos yield repeated frames,
    matching the reference implementation.
    """
    from decord import VideoReader, cpu

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    vlen = len(vr)
    edges = np.linspace(0, vlen, num_segments + 1)
    indices = ((edges[:-1] + edges[1:]) / 2).astype(int).clip(0, vlen - 1)
    return vr.get_batch(indices).asnumpy()


class InternVL25Adapter:
    """InternVL2.5-specific handling for the VIOS trainer.

    Images stay PIL (the processor does dynamic 448px tiling, max 6 patches +
    thumbnail, from the model's preprocessor configs — which vLLM reads too,
    keeping both engines' token accounting identical). Videos are pre-sampled
    to VIDEO_NUM_FRAMES uint8 frame arrays.
    """

    name = "internvl2.5"
    model_cls = InternVLForConditionalGeneration

    system_message = SYSTEM_MESSAGE

    # Memory-optimized fused path: forwards return hidden states and the
    # lm_head is applied chunk-by-chunk inside the JSD (fused_lm_head_jsd_loss),
    # so full [B, C, V] logits tensors are never materialized. Required for
    # max_completion_length=4096+ runs.
    fused_loss = True

    # Completions pad to the GLOBAL max across ranks so every rank runs the
    # same number of chunked lm_head invocations downstream (otherwise
    # per-chunk ZeRO-3 allgathers diverge and NCCL hangs).
    global_max_completion_padding = True

    # Use the processor's default special-token handling.
    add_special_tokens = None

    # Context budget: a 32-frame video prompt is ~8.5k tokens (32 x 258
    # frame blocks + labels + system + question). vLLM only sees student
    # prompts, so 20480 gives the full 8192-token completion headroom for
    # both videos and images inside InternVL2.5's 32k context. Teacher
    # prompts only go through the HF forward (32k).
    vllm_extra_kwargs = {"max_model_length": 20480}

    def configure_processor(self, processing_class):
        # Image tiling (448px tiles, max_patches=6 + thumbnail) and video
        # frame transform (448px, ImageNet stats) come from the model's
        # preprocessor configs — nothing to override.
        pass

    def load_media(self, data_type, media_path, msgs):
        """Load media natively: PIL for images, sampled frames for videos.

        The SAME objects are handed to vLLM (multi_modal_data) and the HF
        processor, so generation and the forward passes see identical
        vision tokens.
        """
        if data_type == 'image':
            image_inputs = [Image.open(media_path).convert('RGB')]
            video_inputs = None
            mm_data = image_inputs[0]
        else:
            image_inputs = None
            video_inputs = [_sample_video_frames(media_path)]
            mm_data = video_inputs[0]
        return image_inputs, video_inputs, mm_data

    def postprocess_prompt_inputs(self, prompt_inputs, processing_class):
        # The InternVL processor interleaves image tiles and video frames from
        # the whole batch into a single pixel_values tensor, so the ViT runs
        # exactly once per forward on every ZeRO-3 rank — no per-modality
        # call-count mismatch is possible, and no dummy tokens are needed.
        return prompt_inputs

    def prepare_forward(self, prompt_inputs, completion_len, device, unwrapped):
        pass

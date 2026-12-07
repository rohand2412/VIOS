"""Model family adapters for the VIOS trainer.

Each adapter encapsulates everything model-specific: the HF model class,
vision preprocessing, prompt/system-message conventions, tokenizer quirks,
and which forward/loss path the trainer should run. The trainer itself is
model-agnostic and consults the adapter at each divergence point.
"""

MODEL_FAMILIES = ("qwen2.5-vl", "internvl2.5")


def get_adapter(model_family: str, max_pixels=None, min_pixels=None):
    """Instantiate the adapter for a model family.

    Args:
        model_family: One of MODEL_FAMILIES.
        max_pixels/min_pixels: Qwen2.5-VL smart-resize pixel budgets
            (ignored by InternVL2.5, which uses fixed 448px tiles).
    """
    if model_family == "qwen2.5-vl":
        from models.qwen25_vl import Qwen25VLAdapter
        return Qwen25VLAdapter(max_pixels=max_pixels, min_pixels=min_pixels)
    if model_family == "internvl2.5":
        from models.internvl25 import InternVL25Adapter
        return InternVL25Adapter()
    raise ValueError(
        f"Unknown model_family: {model_family!r}. Choices: {MODEL_FAMILIES}"
    )

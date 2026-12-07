"""Convert plain OpenGVLab InternVL2.5 checkpoints (custom InternVLChatModel
format) to the HF-native InternVLForConditionalGeneration format used by
transformers >= 4.52 / vLLM.

Usage:
    python tools/convert_internvl25_to_hf.py --size 8b [--models_dir <dir>]
    python tools/convert_internvl25_to_hf.py --size 4b [--models_dir <dir>]

Expected inputs under --models_dir (download from HuggingFace first):
    8b: InternVL2_5-8B (plain) + InternVL2_5-8B-MPO-hf (HF-format reference)
    4b: InternVL2_5-4B (plain) + InternVL2_5-8B-HF (the 8B conversion output,
        used as the layout/sidecar template — run --size 8b first)

Outputs: InternVL2_5-8B-HF / InternVL2_5-4B-HF under --models_dir.

--size 8b (InternLM2.5-7B backbone):
  Only the weights come from the plain checkpoint. Config, tokenizer,
  processor, and chat template are copied from InternVL2_5-8B-MPO-hf
  (identical architecture — the only ready-made HF-format InternVL2.5-8B),
  with two local overrides applied to the copied configs:
    - preprocessor_config.json: max_patches 12 -> 6 (author finetune recipe)
    - video_preprocessor_config.json: written from scratch with 448px +
      ImageNet stats (the transformers class defaults of 384px + CLIP stats
      are wrong for InternVL2.5)
  Key mappings are taken from the two official conversion tools:
    - vision/projector: InternVL repo tools/internvl_custom2hf.py
    - InternLM2 -> Llama LLM remap: InternLM repo tools/convert2llama.py
  Output shards mirror the MPO-hf reference shard-for-shard, and the script
  asserts exact key-set and shape equality against the reference index.

--size 4b (Qwen2.5-3B backbone):
  - The 4B's LLM weights are already standard HF Qwen2 layout inside the
    custom checkpoint (separate q/k/v_proj with biases, mlp.gate/up/down_proj)
    — no fused wqkv split, no InternLM2->Llama remap. The LLM branch is a
    passthrough rename.
  - No upstream 4B MPO-hf reference exists (only 2B/8B), so config and
    sidecars are assembled locally instead of copied:
    - vision_config / top-level layout / chat_template.jinja / processor and
      (video_)preprocessor configs from the InternVL2_5-8B-HF conversion —
      the 4B uses the identical InternViT-300M tower and identical
      string-based im_start prompt format.
    - text_config from the plain 4B llm_config, normalized through Qwen2Config.
    - tokenizer materialized from the plain 4B repo's slow Qwen2 files
      (vocab.json/merges.txt/added_tokens.json) via AutoTokenizer.save_pretrained.
    - image_token_id re-derived from the 4B tokenizer (<IMG_CONTEXT> lives at
      a different id in the Qwen vocab than in the 8B's InternLM vocab).
  - Structural validation is against a meta-device instantiation of
    InternVLForConditionalGeneration from the assembled config.

Both sizes: tie_word_embeddings pinned False at both config levels, and
tokenizer model_max_length raised to the real 32k context.
"""

import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# InternLM2.5-7B attention geometry (from the 8B config.json llm_config)
NUM_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
KV_GROUPS = NUM_HEADS // NUM_KV_HEADS  # 4


def split_wqkv(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """InternLM2 fused wqkv -> Llama q/k/v (per InternLM tools/convert2llama.py)."""
    gs = 2 + KV_GROUPS
    v = v.reshape(NUM_KV_HEADS, gs, HEAD_DIM, -1)
    wq, wk, wv = torch.split(v, [KV_GROUPS, 1, 1], dim=1)
    return (
        wq.reshape(-1, wq.shape[-1]).clone(),
        wk.reshape(-1, wk.shape[-1]).clone(),
        wv.reshape(-1, wv.shape[-1]).clone(),
    )


def convert_vision_key(key: str) -> str:
    """vision_model.* (custom) -> vision_tower.* (HF), per internvl_custom2hf.py."""
    key = key.replace("vision_model.", "vision_tower.")
    key = key.replace("embeddings.class_embedding", "embeddings.cls_token")
    key = key.replace("embeddings.patch_embedding", "embeddings.patch_embeddings.projection")
    key = key.replace("embeddings.position_embedding", "embeddings.position_embeddings")
    key = key.replace("encoder.layers.", "encoder.layer.")
    key = key.replace(".attn.proj.", ".attention.projection_layer.")
    key = key.replace(".norm1.", ".layernorm_before.")
    key = key.replace(".norm2.", ".layernorm_after.")
    key = key.replace(".ls1", ".lambda_1")
    key = key.replace(".ls2", ".lambda_2")
    return key


def convert_llm_key(key: str) -> str:
    """language_model.model.* InternLM2 names -> Llama names (per convert2llama.py)."""
    key = key.replace(".attention.wo.", ".self_attn.o_proj.")
    key = key.replace(".feed_forward.w1.", ".mlp.gate_proj.")
    key = key.replace(".feed_forward.w2.", ".mlp.down_proj.")
    key = key.replace(".feed_forward.w3.", ".mlp.up_proj.")
    key = key.replace(".attention_norm.", ".input_layernorm.")
    key = key.replace(".ffn_norm.", ".post_attention_layernorm.")
    key = key.replace(".tok_embeddings.", ".embed_tokens.")
    return key


def _load_state(src):
    src_index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    state = {}
    for shard in sorted(set(src_index["weight_map"].values())):
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            for k in f.keys():
                state[k] = f.get_tensor(k)
    print(f"Loaded {len(state)} source tensors")
    return state


# ---------------------------------------------------------------------------
# 8B path
# ---------------------------------------------------------------------------

def convert_8b(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if k.startswith("vision_model.encoder.layers.") and ".attn.qkv." in k:
            # InternViT fused qkv -> equal thirds (per internvl_custom2hf.py)
            d = v.shape[0] // 3
            base = convert_vision_key(k).replace(".attn.qkv.", ".attention.")
            suffix = base.rsplit(".", 1)[1]  # weight | bias
            prefix = base.rsplit(".", 1)[0]
            out[f"{prefix}.q_proj.{suffix}"] = v[:d].clone()
            out[f"{prefix}.k_proj.{suffix}"] = v[d : 2 * d].clone()
            out[f"{prefix}.v_proj.{suffix}"] = v[2 * d :].clone()
        elif k.startswith("vision_model."):
            out[convert_vision_key(k)] = v
        elif k.startswith("mlp1."):
            key = k.replace("mlp1.0.", "multi_modal_projector.layer_norm.")
            key = key.replace("mlp1.1.", "multi_modal_projector.linear_1.")
            key = key.replace("mlp1.3.", "multi_modal_projector.linear_2.")
            out[key] = v
        elif ".attention.wqkv." in k:
            q, kk, vv = split_wqkv(v)
            prefix = convert_llm_key(k).replace(".attention.wqkv.weight", "")
            out[f"{prefix}.self_attn.q_proj.weight"] = q
            out[f"{prefix}.self_attn.k_proj.weight"] = kk
            out[f"{prefix}.self_attn.v_proj.weight"] = vv
        elif k == "language_model.output.weight":
            out["language_model.lm_head.weight"] = v
        elif k.startswith("language_model.model."):
            out[convert_llm_key(k)] = v
        else:
            raise ValueError(f"Unmapped source key: {k}")
    return out


def main_8b(models_dir):
    src = os.path.join(models_dir, "InternVL2_5-8B")
    ref = os.path.join(models_dir, "InternVL2_5-8B-MPO-hf")
    out_dir = os.path.join(models_dir, "InternVL2_5-8B-HF")

    ref_index = json.load(open(os.path.join(ref, "model.safetensors.index.json")))

    state = _load_state(src)
    converted = convert_8b(state)
    del state

    # Structural validation against the MPO-hf reference
    ref_map = ref_index["weight_map"]
    missing = set(ref_map) - set(converted)
    unexpected = set(converted) - set(ref_map)
    assert not missing, f"Missing keys vs reference: {sorted(missing)[:10]}"
    assert not unexpected, f"Unexpected keys vs reference: {sorted(unexpected)[:10]}"
    for k, v in converted.items():
        with safe_open(os.path.join(ref, ref_map[k]), framework="pt") as f:
            ref_shape = tuple(f.get_slice(k).get_shape())
        assert tuple(v.shape) == ref_shape, f"{k}: {tuple(v.shape)} != ref {ref_shape}"
        assert v.dtype == torch.bfloat16, f"{k}: dtype {v.dtype}"
    print(f"Validated {len(converted)} keys: exact key-set and shape match vs reference")

    # Rename to the current transformers layout (model.* prefix, top-level
    # lm_head). transformers 5.3 loads this natively and vLLM's interns1
    # hf_to_vllm_mapper only understands this layout (the legacy MPO-hf
    # layout raises KeyError: 'model.embed_tokens.weight' in vLLM).
    def to_new_style(k: str) -> str:
        if k == "language_model.lm_head.weight":
            return "lm_head.weight"
        if k.startswith("language_model.model."):
            return k.replace("language_model.model.", "model.language_model.")
        return "model." + k

    # Save shards mirroring the reference shard assignment, with renamed keys
    os.makedirs(out_dir, exist_ok=True)
    shards = {}
    for k, shard in ref_map.items():
        shards.setdefault(shard, {})[to_new_style(k)] = converted[k]
    for shard, tensors in sorted(shards.items()):
        save_file(tensors, os.path.join(out_dir, shard), metadata={"format": "pt"})
        print(f"Saved {shard} ({len(tensors)} tensors)")
    ref_index["weight_map"] = {to_new_style(k): shard for k, shard in ref_map.items()}
    json.dump(ref_index, open(os.path.join(out_dir, "model.safetensors.index.json"), "w"), indent=2)

    # config.json with tie_word_embeddings pinned to False: InternLM2.5 has a
    # separate output matrix. The reference config omits the field, so the
    # top-level InternVLConfig inherits PretrainedConfig's default True, which
    # makes vLLM build a tied Llama (KeyError: 'model.embed_tokens.weight')
    # and makes transformers warn about refusing to tie.
    cfg = json.load(open(os.path.join(ref, "config.json")))
    cfg["tie_word_embeddings"] = False
    cfg["text_config"]["tie_word_embeddings"] = False
    # The reference leaves architectures=["InternLM2ForCausalLM"] in text_config
    # (a leftover from the source model). vLLM resolves the LM implementation
    # from this field and would expect InternLM2-style weight names; the
    # converted weights are Llama-layout (model_type is already "llama").
    cfg["text_config"]["architectures"] = ["LlamaForCausalLM"]
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    # Sidecars from the reference
    for name in [
        "generation_config.json", "processor_config.json",
        "chat_template.jinja", "tokenizer.json", "tokenizer.model",
        "special_tokens_map.json", "added_tokens.json",
    ]:
        shutil.copy(os.path.join(ref, name), out_dir)

    # tokenizer_config with model_max_length raised to the real 32k context
    # (the reference's 8192 makes the tokenizer warn on every long prompt)
    tok_cfg = json.load(open(os.path.join(ref, "tokenizer_config.json")))
    tok_cfg["model_max_length"] = 32768
    json.dump(tok_cfg, open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=2)

    # preprocessor_config with the author-recipe tile cap (12 -> 6)
    pre = json.load(open(os.path.join(ref, "preprocessor_config.json")))
    pre["max_patches"] = 6
    json.dump(pre, open(os.path.join(out_dir, "preprocessor_config.json"), "w"), indent=2)

    # video_preprocessor_config: 448px + ImageNet stats (InternVL2.5 uses the same
    # frame transform as images; the transformers class defaults are 384px + CLIP)
    video_pre = {
        "video_processor_type": "InternVLVideoProcessor",
        "processor_class": "InternVLProcessor",
        "do_convert_rgb": True,
        "do_resize": True,
        "size": {"height": 448, "width": 448},
        "default_to_square": True,
        "resample": 3,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "do_sample_frames": False,
        "initial_shift": True,
    }
    json.dump(video_pre, open(os.path.join(out_dir, "video_preprocessor_config.json"), "w"), indent=2)

    print(f"Done: {out_dir}")


# ---------------------------------------------------------------------------
# 4B path
# ---------------------------------------------------------------------------

def convert_4b(state: dict) -> dict:
    """Emit keys directly in the current transformers layout (model.* prefix,
    top-level lm_head) — the only layout vLLM's interns1 mapper understands."""
    out = {}
    for k, v in state.items():
        if k.startswith("vision_model.encoder.layers.") and ".attn.qkv." in k:
            # InternViT fused qkv -> equal thirds (per internvl_custom2hf.py)
            d = v.shape[0] // 3
            base = convert_vision_key(k).replace(".attn.qkv.", ".attention.")
            suffix = base.rsplit(".", 1)[1]  # weight | bias
            prefix = base.rsplit(".", 1)[0]
            out[f"model.{prefix}.q_proj.{suffix}"] = v[:d].clone()
            out[f"model.{prefix}.k_proj.{suffix}"] = v[d : 2 * d].clone()
            out[f"model.{prefix}.v_proj.{suffix}"] = v[2 * d :].clone()
        elif k.startswith("vision_model."):
            out["model." + convert_vision_key(k)] = v
        elif k.startswith("mlp1."):
            key = k.replace("mlp1.0.", "multi_modal_projector.layer_norm.")
            key = key.replace("mlp1.1.", "multi_modal_projector.linear_1.")
            key = key.replace("mlp1.3.", "multi_modal_projector.linear_2.")
            out["model." + key] = v
        elif k == "language_model.lm_head.weight":
            out["lm_head.weight"] = v
        elif k.startswith("language_model.model."):
            # Already standard Qwen2 names — passthrough
            out[k.replace("language_model.model.", "model.language_model.")] = v
        else:
            raise ValueError(f"Unmapped source key: {k}")
    return out


def build_config_4b(src_cfg: dict, tpl_cfg: dict, image_token_id: int) -> dict:
    from transformers import Qwen2Config

    llm = src_cfg["llm_config"]
    assert llm["architectures"] == ["Qwen2ForCausalLM"], llm["architectures"]
    assert llm.get("tie_word_embeddings") is False, "expected untied embeddings"

    # Normalize through Qwen2Config to shed the generation junk in llm_config
    text = Qwen2Config(
        vocab_size=llm["vocab_size"],
        hidden_size=llm["hidden_size"],
        intermediate_size=llm["intermediate_size"],
        num_hidden_layers=llm["num_hidden_layers"],
        num_attention_heads=llm["num_attention_heads"],
        num_key_value_heads=llm["num_key_value_heads"],
        hidden_act=llm["hidden_act"],
        max_position_embeddings=llm["max_position_embeddings"],
        rms_norm_eps=llm["rms_norm_eps"],
        rope_theta=llm["rope_theta"],
        use_sliding_window=llm.get("use_sliding_window", False),
        sliding_window=llm.get("sliding_window"),
        max_window_layers=llm.get("max_window_layers"),
        attention_dropout=llm.get("attention_dropout", 0.0),
        tie_word_embeddings=False,
    ).to_dict()
    text["architectures"] = ["Qwen2ForCausalLM"]
    text["torch_dtype"] = "bfloat16"
    for junk in ("transformers_version", "bos_token_id", "eos_token_id"):
        text.pop(junk, None)

    # The 4B shares the 8B's InternViT-300M tower — sanity-check the custom
    # config agrees with the template's converted vision_config before copying.
    src_vis = src_cfg["vision_config"]
    tpl_vis = tpl_cfg["vision_config"]
    for src_key, tpl_key in [
        ("hidden_size", "hidden_size"),
        ("num_hidden_layers", "num_hidden_layers"),
        ("intermediate_size", "intermediate_size"),
        ("num_attention_heads", "num_attention_heads"),
    ]:
        assert src_vis[src_key] == tpl_vis[tpl_key], (
            f"vision {src_key}: {src_vis[src_key]} != template {tpl_vis[tpl_key]}"
        )

    cfg = {k: v for k, v in tpl_cfg.items() if k not in ("text_config", "vision_config")}
    cfg["image_token_id"] = image_token_id
    cfg["tie_word_embeddings"] = False
    cfg["text_config"] = text
    cfg["vision_config"] = tpl_vis
    return cfg


def main_4b(models_dir):
    from transformers import AutoTokenizer

    src = os.path.join(models_dir, "InternVL2_5-4B")
    tpl = os.path.join(models_dir, "InternVL2_5-8B-HF")  # layout/sidecar template
    out_dir = os.path.join(models_dir, "InternVL2_5-4B-HF")

    if not os.path.isdir(tpl):
        raise SystemExit(
            f"Missing template {tpl}: run this script with --size 8b first "
            f"(the 4B conversion copies layout/sidecars from the 8B output)."
        )

    state = _load_state(src)
    converted = convert_4b(state)
    del state
    for k, v in converted.items():
        assert v.dtype == torch.bfloat16, f"{k}: dtype {v.dtype}"

    # Tokenizer: materialize fast tokenizer from the slow Qwen2 files
    tokenizer = AutoTokenizer.from_pretrained(src)
    image_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    assert isinstance(image_token_id, int) and image_token_id >= 0
    print(f"image_token_id (<IMG_CONTEXT>) = {image_token_id}")

    tpl_cfg = json.load(open(os.path.join(tpl, "config.json")))
    src_cfg = json.load(open(os.path.join(src, "config.json")))
    cfg = build_config_4b(src_cfg, tpl_cfg, image_token_id)

    # Structural validation: exact key-set and shape equality against a
    # meta-device instantiation from the assembled config (replaces the 8B's
    # check against the MPO-hf reference index).
    from transformers import InternVLConfig, InternVLForConditionalGeneration

    cfg_obj = InternVLConfig(**{k: v for k, v in cfg.items() if k != "architectures"})
    with torch.device("meta"):
        meta_model = InternVLForConditionalGeneration(cfg_obj)
    ref = meta_model.state_dict()
    missing = set(ref) - set(converted)
    unexpected = set(converted) - set(ref)
    assert not missing, f"Missing keys vs meta model: {sorted(missing)[:10]}"
    assert not unexpected, f"Unexpected keys vs meta model: {sorted(unexpected)[:10]}"
    for k, v in converted.items():
        assert tuple(v.shape) == tuple(ref[k].shape), (
            f"{k}: {tuple(v.shape)} != meta {tuple(ref[k].shape)}"
        )
    print(f"Validated {len(converted)} keys: exact key-set and shape match vs meta model")

    os.makedirs(out_dir, exist_ok=True)
    save_file(converted, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    print(f"Saved model.safetensors ({len(converted)} tensors)")

    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    # Tokenizer sidecars (writes fast tokenizer.json + configs), then raise
    # model_max_length to the real 32k context and drop any embedded
    # chat_template in favor of the jinja sidecar.
    tokenizer.save_pretrained(out_dir)
    tok_cfg = json.load(open(os.path.join(out_dir, "tokenizer_config.json")))
    tok_cfg["model_max_length"] = 32768
    tok_cfg.pop("chat_template", None)
    # InternVLProcessor reads its media placeholder strings from these named
    # tokenizer attributes (the save above round-trips a plain list here).
    # <video> is a pre-tokenization string placeholder, not a vocab entry.
    tok_cfg["extra_special_tokens"] = {
        "start_image_token": "<img>",
        "end_image_token": "</img>",
        "context_image_token": "<IMG_CONTEXT>",
        "video_token": "<video>",
    }
    json.dump(tok_cfg, open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=2)

    # Prompt/processor sidecars from the 8B-HF conversion (identical vision
    # recipe: 448px + ImageNet stats, max_patches 6 + thumbnail; identical
    # string-based chat format)
    for name in [
        "chat_template.jinja", "processor_config.json",
        "preprocessor_config.json", "video_preprocessor_config.json",
    ]:
        shutil.copy(os.path.join(tpl, name), out_dir)

    # Generation config from the plain 4B repo (Qwen2 eos ids)
    shutil.copy(os.path.join(src, "generation_config.json"), out_dir)

    print(f"Done: {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["8b", "4b"], required=True)
    p.add_argument("--models_dir", default=os.environ.get("VIOS_MODELS_DIR", "models"),
                   help="Directory holding the source checkpoints; outputs land here too.")
    args = p.parse_args()

    if args.size == "8b":
        main_8b(args.models_dir)
    else:
        main_4b(args.models_dir)


if __name__ == "__main__":
    main()

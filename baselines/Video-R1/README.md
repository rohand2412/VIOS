# Video-R1 baseline (efficiency comparison)

A minimal, standalone copy of the [Video-R1](https://github.com/tulerfeng/Video-R1)
training stack (GRPO / T-GRPO), carrying our modifications, so the
VIOS-vs-Video-R1 efficiency comparison can be reproduced without the full
upstream repository. Only the training path is included — for evaluation we
use the pipeline in this repo's `eval/` (its prompts and scoring are
the same as in Video-R1's `eval_bench.py`).

## Provenance and modifications

Base: upstream Video-R1 at commit `59d65c3`. Files here:

| File | Status vs upstream |
|---|---|
| `src/open_r1/grpo.py` | modified (also drops upstream's non-vLLM `Qwen2VLGRPOTrainer`, which these runs never used — every run passes `--use_vllm true`) |
| `src/open_r1/trainer/vllm_grpo_trainer_modified.py` | modified |
| `src/open_r1/trainer/efficiency_metrics.py` | new |
| `src/qwen_vl_utils/` | Video-R1's vendored qwen-vl-utils (env-overridable pixel/frame caps; defaults unchanged) |
| `configs/zero3.json` | upstream `local_scripts/zero3.json`, unmodified |

The modifications fall into three groups:

1. **Efficiency instrumentation** (`efficiency_metrics.py` + hooks in the
   trainer): per-microbatch token counters (`tokens/*`), `samples_step`,
   per-token entropy, and `grpo/homogeneous_groups`/
   `grpo/homogeneous_frac` (fraction of reward groups with zero std — no
   advantage signal). Non-embedding param counts are pushed to
   `wandb.config` as `n_llm_params`/`n_vit_params` on the first step.
2. **Colocate vLLM port**: upstream dedicates a spare GPU per node to a
   single vLLM engine owned by the main process. TACC Vista GH200 nodes have
   **one GPU per node**, so the trainer was ported to trl's
   `VLLMGeneration(mode="colocate", enable_sleep_mode=True)` — every rank
   runs its own engine on its own training GPU, waking the KV cache before
   generation and sleeping it after. The gather/broadcast prompt plumbing is
   removed accordingly.
3. **Library-version compatibility** for transformers 5.x / trl 0.29 /
   vLLM 0.16 (attention-mask and `mm_token_type_ids` rebuilds for the
   `[prompt|completion]` forward, `max_prompt_length` moved onto the script
   args, removed kwargs that no longer exist), plus an `--exit_after_steps`
   early-exit callback used to run a fixed 1000-step budget while keeping
   the LR schedule defined by the full epoch.

## Reproducing the efficiency comparison

Install the baseline's extra dependencies into the `vios` env first:

```bash
pip install --no-build-isolation -r requirements.txt   # from this directory
```

Both runs use the same base model (`Qwen2.5-VL-7B-COT-SFT`, see the repo
README) and the Video-R1-260k dataset, bs=1 per device on 4 nodes, lr 1e-6:

1. Video-R1 (this directory): edit the CONFIGURE block, then
   `sbatch train_video_r1.slurm` with `TEMPORAL=true` (full Video-R1) and
   again with `TEMPORAL=false` (GRPO-only ablation).
2. VIOS: `sbatch scripts/train_qwen25_vl_efficiency.slurm` from the repo root
   (passes `--log_efficiency_metrics`).
3. Convert logged token counters to FLOPs with `tools/compute_flops.py`
   (`--run-path <entity/project/run_id>` or `--log <output.log>`).

## Metric contract

- `tokens/*` and `samples_step` are per-microbatch **sums across ranks**;
  multiply by `gradient_accumulation_steps` for per-optimizer-step totals
  (1 in these runs). Requires `--logging_steps 1`.
- FLOPs buckets: `6N` for `tokens/student_fwdbwd_*`; `2N` for
  `tokens/ref_fwd_*`, `tokens/vllm_prefill_*`, and `tokens/vllm_decode_llm`
  (decode is LLM-only). `N` is the non-embedding param count of the LLM
  backbone or ViT respectively (`count_params` in
  `src/open_r1/trainer/efficiency_metrics.py`).

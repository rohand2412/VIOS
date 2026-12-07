# VIOS: Visually-Aware On-Policy Self-Distillation

[[📖 Paper](https://arxiv.org/pdf/2611.11949)] [[🌐 Project Page](https://vision.cs.utexas.edu/projects/VIOS/)] [[🤗 VIOS-Eval](https://huggingface.co/datasets/rohand2412/VIOS-Eval)] [[🤗 VIOS-Qwen2.5-VL-7B](https://huggingface.co/rohand2412/VIOS-Qwen2.5-VL-7B)] [[🤗 VIOS-InternVL2.5-8B](https://huggingface.co/rohand2412/VIOS-InternVL2.5-8B)] [[🤗 VIOS-InternVL2.5-4B](https://huggingface.co/rohand2412/VIOS-InternVL2.5-4B)]

## 👀 About VIOS

Video reasoning hinges on a small number of visually decisive tokens, yet
prevailing post-training methods such as GRPO assign coarse trajectory-level
rewards. We introduce VIOS, a post-training framework that identifies where a
model under-utilizes visual evidence and concentrates learning at those positions.

Our key insight is that a model can **audit its own visual reliance**: the
divergence between its next-token distributions with and without the video
reveals how strongly each prediction depends on the visual input. VIOS turns this
signal into dense, targeted supervision using only a single on-policy rollout
from a single model, without external rewards, judges, or larger teachers.

Across 12 benchmarks spanning general, temporal, spatial, knowledge-intensive, and long-video understanding, VIOS consistently improves three model backbones and outperforms contemporary video-reasoning systems, while training in over $9\times$ fewer steps, $60\times$ fewer FLOPs, and $111\times$ fewer generated tokens.

<p align="center">
  <img src="./images/method.png" alt="Diagram of VIOS: the student produces one on-policy rollout for a video question; the student and an EMA teacher are each run with and without the video, and three JSD comparisons give the distillation loss, the contrastive loss, and the reliance gap that weights each token's objective" width="100%">
</p>

**Overview of VIOS.** A single on-policy rollout provides per-token, vision-aware
supervision through three JSD comparisons between the student and the EMA
teacher: distillation toward the teacher, contrastive separation from the
student's no-vision counterpart, and a reliance gap that emphasizes tokens where
the teacher uses vision and the student does not.

## 🔥 News

- [2026/09/24] Our work is accepted to NeurIPS 2026. See you in Sydney 🇦🇺!

## 📍 Features

- Dense, per-token supervision through an EMA teacher, a contrastive objective,
  and a reliance-gap gate
- Model-agnostic trainer with per-model adapters
- vLLM rollouts colocated with DeepSpeed ZeRO-3 training on the same GPU
- Evaluation across 12 video benchmarks, with strict and tag-tolerant scoring
- Token counters and FLOPs accounting for efficiency comparisons
- Full pipeline: training, ablations, evaluation, and standalone baselines

## 🏆 Performance

<p align="center">
  <img src="./images/main_results.png" alt="Scores on 12 video benchmarks for each baseline and for three backbones with and without VIOS" width="100%">
</p>

**Main results across 12 video understanding benchmarks.** VIOS consistently
improves all three backbone models, with average gains of 3.60, 3.93, and 4.63
points. On Qwen2.5-VL, it ranks first or second on 11 of 12 benchmarks while
requiring over $9\times$ fewer training steps than the baselines.

## 🧠 Visual Reliance in Reasoning

In both examples below, the base model asserts something the video doesn't show
and answers incorrectly, while VIOS reasons from what the video shows and reaches
the correct answer. Shading on the VIOS reasoning shows the magnitude of each
token's training loss, with darker tokens contributing more.

<p align="center">
  <img src="./images/qualitative_backpack.png" alt="Video frames of a person with a backpack and the question of how many objects were taken out; the base model answers 2 and VIOS correctly answers 0" width="85%">
</p>

<p align="center">
  <img src="./images/qualitative_tabletop.png" alt="Video frames of a person moving a green ball on a table and a question about a removed object; the base model says it fell off the table and VIOS correctly answers that no object was removed" width="85%">
</p>

## 📈 Training Efficiency

To compare training cost directly, we also ran VIOS under Video-R1's training
configuration.

<p align="center">
  <img src="./images/efficiency_results.png" alt="Scores on 12 video benchmarks for Video-R1 at 1000 steps and VIOS at 110 steps" width="100%">
</p>

**VIOS† under Video-R1's training configuration.** With 4 GPUs, batch size 1, and
a learning rate of $1\times10^{-6}$, VIOS achieves higher average accuracy than Video-R1 in
over $9\times$ fewer steps.

<p align="center">
  <img src="./images/accuracy_vs_steps.png" alt="Accuracy against training step on TempCompass, Minerva, MVBench, and VSI-Bench for VIOS, Video-R1, and GRPO" width="100%">
</p>

**Accuracy across training on four representative benchmarks.** VIOS matches or
exceeds Video-R1's final accuracy within roughly 100 steps, compared with
approximately 1000 steps for Video-R1 and GRPO. Stars indicate the performance of
the public Video-R1 checkpoint.

<p align="center">
  <img src="./images/training_cost.png" alt="Bar charts of total and per-step FLOPs, samples consumed, and total and per-step tokens generated for VIOS, Video-R1, and GRPO" width="100%">
</p>

**Training cost comparison of VIOS, Video-R1, and GRPO.** VIOS substantially
reduces total and per-step compute, sample consumption, and token generation
through a single on-policy rollout per step.

## 📁 Repository Layout

```
src/            training (entrypoint: src/train.py)
  trainer/      VIOSTrainer, the model-agnostic core
  models/       per-model adapters
  utils/        JSD and contrastive losses, efficiency counters
eval/           evaluation pipeline for the 12 benchmarks
scripts/        SLURM launch scripts (TACC Vista)
configs/        DeepSpeed ZeRO-3 configs
tools/          model conversion, FLOPs accounting
baselines/      standalone baselines for the efficiency study
```

## 📐 Set Up

These steps rebuild the environment of our published runs.

```bash
git clone https://github.com/rohand2412/VIOS
cd VIOS

conda create -n vios python=3.12
conda activate vios

# 1. PyTorch 2.10.0 built for CUDA 12.6
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126

# 2. vLLM 0.16.0, built against the PyTorch above
module load gcc/13.2.0 cuda/12.6
git clone --branch v0.16.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
python use_existing_torch.py   # drop vLLM's own torch pins
pip install -r requirements/build.txt
pip install --no-build-isolation .
cd ..

# 3. aarch64 only: build decord 0.6.0 from source against FFmpeg 4.4
conda install -c conda-forge ffmpeg=4.4.0
git clone --recursive --branch v0.6.0 https://github.com/dmlc/decord.git
cd decord && mkdir build && cd build
cmake .. -DFFMPEG_DIR=$CONDA_PREFIX -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
cd ../python && pip install .
cd ../..

# 4. Everything else
pip install -r requirements.txt
```

pip warns that vLLM requires `transformers<5`. Our runs used transformers 5.3.0
with this vLLM build, so the warning is expected.

### Data

**Training data:** download
[Video-R1-260k](https://huggingface.co/datasets/Video-R1/Video-R1-data) (JSON
and media) and point `DATASET_JSON` and `DATASET_PATH` in the launch scripts at
it.

**Benchmark questions:** clone the converted benchmark JSONs into `benchmarks/`:

```bash
git clone https://huggingface.co/datasets/rohand2412/VIOS-Eval benchmarks
```

**Benchmark media:** download each benchmark's videos from its official source
and lay them out under `benchmark-media/` (override with `VIOS_MEDIA_ROOT`) so
the subpaths match `BENCH_ROOTS` in `eval/config.py`:

```
benchmark-media/
  MVBench/video/            TempCompass/videos/       VideoMME/data/
  VideoMMMU/flat/           VSIBench/                 MMVU/
  MLVU/                     LongVideoBench/videos/    TVBench/video/
  VideoMathQA/              SciVideoBench/            MINERVA/
```

VideoMMMU ships in subject folders, but eval expects its videos in one folder.
After unzipping, link them into `flat/`:

```bash
cd benchmark-media/VideoMMMU && mkdir -p flat
for s in Art Business Engineering Humanities Medicine Science; do
  ln -s "$PWD/$s"/*.mp4 flat/
done
```

For MLVU, download [MLVU_dev](https://huggingface.co/datasets/sy1998/MLVU_dev) and
unzip it into `MLVU/`. Eval expects all its videos in one folder, while the original
MLVU release splits them into subfolders.

MVBench needs a few extra steps after unzipping. Its `nturgbd/` clips aren't in the
download: get the ones listed in its `MVBench_videos_ntu.txt` from
[NTU RGB+D](https://rose1.ntu.edu.sg/dataset/actionRecognition/). Then merge in the
extra clips from `data0613/` and convert everything that isn't mp4 with FFmpeg:

```bash
cd benchmark-media/MVBench/video
cp -r data0613/* .   # extra star/ and clevrer/ clips

# ssv2_video/ is webm and nturgbd/ is avi
for f in ssv2_video/*.webm nturgbd/*.avi; do
  ffmpeg -i "$f" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" "${f%.*}.mp4"
done

# tvqa/ is folders of JPEG frames at 3 fps
for d in tvqa/frames_fps3_hq/*/; do
  ffmpeg -framerate 3 -i "${d}%05d.jpg" -pix_fmt yuv420p "${d%/}.mp4"
done
```

A missing video doesn't stop eval: it's scored as wrong and logged as `FAIL`. After
preprocessing, check that none were missed:

```bash
grep FAIL logs/eval/preprocess/rank_*.log
```

Preprocessing skips benchmarks that are already cached. After adding missing
videos, delete that benchmark's files in `eval-runs/cache/videos/` and run it again.

### Base Models

Base models are downloaded into `models/`, which git ignores.

**[Qwen2.5-VL-7B-COT-SFT](https://huggingface.co/Video-R1/Qwen2.5-VL-7B-COT-SFT):**
download it, then apply three config patches:

```bash
hf download Video-R1/Qwen2.5-VL-7B-COT-SFT --revision f71f0f1e22c015007fccd080eef87824fe292a10 --local-dir models/Qwen2.5-VL-7B-COT-SFT
```

1. `config.json`: delete `"torch_dtype": "float32"` from `vision_config`, so the
   ViT inherits the top-level bf16 instead of running in fp32.
2. `preprocessor_config.json`: set `max_pixels` to `12845056` (the Instruct
   value). The checkpoint's `401408` makes vLLM pre-allocate about 10 GB more KV
   cache, which OOMs training at batch size 8. Training itself is unaffected,
   since its pixel limits come from `--min_pixels` and `--max_pixels`.
3. `preprocessor_config.json`: set `image_processor_type` to
   `"Qwen2VLImageProcessor"`. The checkpoint's `Qwen2_5_VLImageProcessor` is not
   registered in transformers 5.x.

**[InternVL2.5-8B](https://huggingface.co/OpenGVLab/InternVL2_5-8B) / [InternVL2.5-4B](https://huggingface.co/OpenGVLab/InternVL2_5-4B):**
download the plain checkpoints and convert them to the HF-native format. The 8B
conversion uses
[InternVL2_5-8B-MPO-hf](https://huggingface.co/OpenGVLab/InternVL2_5-8B-MPO-hf)
as its reference, and the 4B conversion uses the 8B output as a template, so
convert 8B first. This writes `models/InternVL2_5-8B-HF` and
`models/InternVL2_5-4B-HF`:

```bash
hf download OpenGVLab/InternVL2_5-8B --revision e9e4c0dc1db56bfab10458671519b7fa3dd29463 --local-dir models/InternVL2_5-8B
hf download OpenGVLab/InternVL2_5-8B-MPO-hf --revision 543db189852edd2dbf0c0395c6afe4159cdc842f --local-dir models/InternVL2_5-8B-MPO-hf
python tools/convert_internvl25_to_hf.py --size 8b

hf download OpenGVLab/InternVL2_5-4B --revision 2cf4a8158bbc40d35015e7c63b527890de4d27b3 --local-dir models/InternVL2_5-4B
python tools/convert_internvl25_to_hf.py --size 4b
```

## 🚀 Training

Edit the `CONFIGURE` block of a launch script (conda root, model and data
paths), then submit it from the repo root:

```bash
sbatch scripts/train_qwen25_vl.slurm       # Qwen2.5-VL-7B
sbatch scripts/train_internvl25_8b.slurm   # InternVL2.5-8B
sbatch scripts/train_internvl25_4b.slurm   # InternVL2.5-4B
```

### Ablations

To run an ablation, change these flags on `src/train.py`:

- `--contrastive_weight <w>`: weight of the contrastive objective. `0` disables
  both the contrastive term and the gate.
- Omit `--gate`: the contrastive term is subtracted un-gated, and the
  distillation loss is left un-gated.
- Omit `--ema_teacher`: the teacher stays a frozen copy of the base model.
  Otherwise, `--ema_momentum` sets the EMA momentum (default 0.99).

### Efficiency Comparison

`baselines/` contains the standalone baselines (Video-R1 and its GRPO-only
ablation), instrumented with the same token counters as VIOS. The full protocol
is in [baselines/Video-R1/README.md](baselines/Video-R1/README.md). In short:

```bash
# 1. Training runs (same base model, batch size 1, lr 1e-6, 4 nodes)
sbatch scripts/train_qwen25_vl_efficiency.slurm          # VIOS
(cd baselines/Video-R1 && sbatch train_video_r1.slurm)   # Run with TEMPORAL=true, then false

# 2. Convert token counters to FLOPs
python tools/compute_flops.py --run-path <entity/project/run_id>
```

The VIOS run logs its counters with `--log_efficiency_metrics`, which requires
`--logging_steps 1` and supports Qwen2.5-VL only.

## 🔮 Evaluation

To evaluate our models directly, download
[VIOS-Qwen2.5-VL-7B](https://huggingface.co/rohand2412/VIOS-Qwen2.5-VL-7B),
[VIOS-InternVL2.5-8B](https://huggingface.co/rohand2412/VIOS-InternVL2.5-8B), or
[VIOS-InternVL2.5-4B](https://huggingface.co/rohand2412/VIOS-InternVL2.5-4B)
into `models/`:

```bash
hf download rohand2412/VIOS-Qwen2.5-VL-7B --local-dir models/VIOS-Qwen2.5-VL-7B
```

Then point `MODEL_PATH` at it in step 2. Our reported InternVL2.5 scores use
`--loose` in step 3.

1. **Preprocess** once per model family. This decodes the benchmark videos into
   a per-rank cache:

   ```bash
   sbatch scripts/preprocess.slurm   # set MODEL_FAMILY in the CONFIGURE block
   ```

2. **Evaluate** a model or checkpoint:

   ```bash
   sbatch scripts/eval.slurm         # set MODEL_PATH, MODEL_FAMILY, FILE_NAME
   ```

   - Use a new `FILE_NAME` for each model. Eval skips any benchmark that already
     has results under that name.
   - Use the same number of nodes as in step 1. With fewer, part of each benchmark
     is silently left out. To change the number of nodes, delete
     `eval-runs/cache/videos/` and preprocess again.

3. **Print** score tables (rows are runs, columns are benchmarks):

   ```bash
   python eval/print_results.py <FILE_NAME> [<FILE_NAME> ...]
   python eval/print_results.py <FILE_NAME> --loose   # tag-tolerant scoring
   ```

Results are written to `eval-runs/results/<FILE_NAME>/`, one JSON per benchmark.
Evaluation samples up to 32 frames per video, and generation uses T=0.1,
top_p=0.001, and up to 1024 new tokens.

Scoring is strict by default: answers must appear inside `<answer>` tags. Each
run also records loose, tag-tolerant metrics (`loose_acc`, `tag_rate`), which
extract a best-guess answer from untagged output before applying the same
comparison. These are useful for base models that don't emit the tag format.

## 🙏 Acknowledgements

We sincerely appreciate the contributions of the open-source community. The
related projects are as follows: [OPSD](https://github.com/siyan-zhao/OPSD),
[Video-R1](https://github.com/tulerfeng/Video-R1)

## ✍️ Citation

If you find our work helpful for your research, please consider citing our work.

```bibtex
@inproceedings{dugad2026vios,
  title={Watching Itself Watch: Self-Auditing Visual Reliance for Video Reasoning},
  author={Dugad, Rohan and Luo, Mi and Grauman, Kristen},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

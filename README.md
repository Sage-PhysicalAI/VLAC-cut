# VLAC-Cut

**Video-based task progress estimation for robot manipulation.**

[Paper](https://arxiv.org/abs/2607.09776) · [Code](https://github.com/InternRobotics/VLAC-cut) · [Model](https://huggingface.co/InternRobotics/VLAC-Cut) · [Benchmark](https://huggingface.co/datasets/InternRobotics/VLAC-Cut-Benchmark)

VLAC-Cut predicts how a robot task progresses over time from a natural-language instruction and an execution video. Instead of assuming that progress always increases with time, the model captures non-monotonic execution patterns including advancement, stagnation, regression, and recovery.

This GitHub repository is the code and documentation entry point. Model weights are hosted at `InternRobotics/VLAC-Cut`, and the full Video Progress Benchmark data are hosted at `InternRobotics/VLAC-Cut-Benchmark`.

## Highlights

- **Video-level progress understanding:** reasons over robot videos rather than isolated images or image pairs, and cuts the video into good segments and bad segments.
- **Non-monotonic process modeling:** recognizes advancement, stagnation, regression, and recovery.
- **General understanding capability:** enables zero-shot generalization across tasks, scenes, and viewpoints.
- **Coarse/Fine-grained flexible:** adjusts the frequency of video understanding, achieving progress analysis from coarse-grained to fine-grained.

## Model at a Glance

| Property | Description |
|---|---|
| Base model | `Qwen/Qwen3-VL-30B-A3B-Instruct` |
| Input | Task instruction, optional task plan, and sampled video frames |
| Output | Timestamped task progress |
| Flexible video sampling rate | `2 Hz`-`20 Hz` (default: `2.0`) |

## Repository Contents

```text
examples/
  example_01/episode.mp4
  example_02/episode.mp4
  example_03/episode.mp4
  reference_outputs/

scripts/
  run_example.py
  build_vpb_manifest.py
  run_vpb_inference.py
  evaluate_vpb_predictions.py
  utils/

docs/
  evaluate_on_vpb.md
```

This repository does not store model weights or the full VPB video archives.

## Installation

```bash
git clone https://github.com/InternRobotics/VLAC-cut
cd VLAC-cut
pip install -r requirements.txt
```

The default model id is `InternRobotics/VLAC-Cut`. You can also pass a local checkpoint directory with `--model-path`.

## Run VLAC-Cut on Examples

![VLAC-Cut example predictions](examples/reference_outputs/vlac_cut_examples.gif)

`example_01`

```bash
python scripts/run_example.py \
  --model-path InternRobotics/VLAC-Cut \
  --video-path examples/example_01/episode.mp4 \
  --task-instruction "抓取紫色方块使其从方形洞口落入积木桶中" \
  --task-plan $'爪夹开始移动：0%\n爪夹接近紫色方块：20%\n爪夹抓紧紫色方块：40%\n爪夹抓紧紫色方块接近方形洞口：60%\n爪夹将紫色方块对准方形洞口：80%\n紫色方块从方形洞口落入积木桶中，爪夹移开：100%' \
  --output-jsonl outputs/example_01.jsonl
```

`example_02`

```bash
python scripts/run_example.py \
  --model-path InternRobotics/VLAC-Cut \
  --video-path examples/example_02/episode.mp4 \
  --task-instruction "把洋葱放进快递箱里。" \
  --task-plan $'开始移动:0%\n爪夹靠近洋葱:20%\n爪夹抓取洋葱:40%\n爪夹抓住洋葱接近快递箱:60%\n爪夹将洋葱放入快递箱:80%\n爪夹松开,洋葱落入快递箱:100%' \
  --output-jsonl outputs/example_02.jsonl
```

`example_03`

```bash
python scripts/run_example.py \
  --model-path InternRobotics/VLAC-Cut \
  --video-path examples/example_03/episode.mp4 \
  --task-instruction "将三角烧杯放在三脚架上。" \
  --task-plan $'爪夹准备移动：0%\n爪夹开始移动：10%\n爪夹靠近三角烧杯：20%\n爪夹抓取三角烧杯：40%\n爪夹合拢并靠近三脚架：60%\n爪夹移动到三脚架的正上方：80%\n爪夹松开，三角烧杯落在三脚架上：100%' \
  --output-jsonl outputs/example_03.jsonl
```

Main arguments:

- `--model-path`: Hugging Face model id or local checkpoint path.
- `--video-path`: input video path.
- `--task-instruction`: natural-language task description.
- `--task-plan`: optional step-by-step task plan.
- `--sample-hz`: video sampling rate. Default: `2.0`.
- `--prompt`: optional full-prompt override.
- `--output-jsonl`: optional output path; if omitted, the model response is printed only.

Render a prediction preview:

```bash
python scripts/utils/render_prediction_video.py \
  --input-jsonl outputs/example_01.jsonl \
  --output-video outputs/example_01_pred_progress.mp4
```

Use the corresponding JSONL path to render `example_02` or `example_03`.

Reference outputs for the bundled examples are provided under `examples/reference_outputs/`.

## Video Progress Benchmark

The Video Progress Benchmark (VPB) evaluates process-level robot task progress estimation. It tests whether a model can capture advancement, stagnation, regression, and recovery throughout a robot execution video.

The benchmark release is hosted on Hugging Face:

```bash
huggingface-cli download InternRobotics/VLAC-Cut-Benchmark \
  --repo-type dataset \
  --local-dir /path/to/VLAC-Cut-Benchmark
```

The dataset repository contains official splits and video archives. This GitHub repository contains the evaluation code.

## Reproduce VLAC-Cut on VPB

Unpack the benchmark video archive:

```bash
mkdir -p /path/to/vpb_videos
tar -xf /path/to/VLAC-Cut-Benchmark/data/test_videos.tar -C /path/to/vpb_videos
```

Extract benchmark frames:

```bash
python scripts/utils/extract_vpb_frames.py \
  --benchmark-root /path/to/VLAC-Cut-Benchmark/splits \
  --data-root /path/to/vpb_videos \
  --frames-root /path/to/vpb_frames
```

Build the VLAC-Cut evaluation manifest:

```bash
python scripts/build_vpb_manifest.py \
  --benchmark-root /path/to/VLAC-Cut-Benchmark/splits \
  --frames-root /path/to/vpb_frames \
  --out manifests/vlac_cut_vpb_eval.jsonl
```

Run VLAC-Cut batch inference:

```bash
python scripts/run_vpb_inference.py \
  --model-path InternRobotics/VLAC-Cut \
  --manifest manifests/vlac_cut_vpb_eval.jsonl \
  --out predictions/vlac_cut_predictions.jsonl
```

For a small end-to-end smoke run, add `--limit 2` before launching the full benchmark.

Evaluate predictions:

```bash
python scripts/evaluate_vpb_predictions.py \
  --benchmark-root /path/to/VLAC-Cut-Benchmark/splits \
  --predictions predictions/vlac_cut_predictions.jsonl \
  --out-json reports/vlac_cut_vpb_eval.json \
  --out-md reports/vlac_cut_vpb_eval.md
```

See [docs/evaluate_on_vpb.md](docs/evaluate_on_vpb.md) for accepted prediction formats and metric details.

## Citation

```bibtex
@misc{zhai2026maximizinghumanefficiencylargescale,
      title={Maximizing Human Efficiency in Large-Scale Robot Post-Training via VLAC-Cut Guided Pipeline}, 
      author={Shaopeng Zhai and Qi Zhang and Tianyi Zhang and Haoran Zhang and Fuxian Huang and Zhanhui Lin and Zijun Xu},
      year={2026},
      eprint={2607.09776},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2607.09776}, 
}
```

## License

The GitHub code is released under the MIT License. Model weights, benchmark videos, and third-party source data may have additional terms in their corresponding Hugging Face repositories.

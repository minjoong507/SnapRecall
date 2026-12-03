# SnapRecall: Real-Time Video Understanding with Cumulative Memory Routing


[![arXiv](https://img.shields.io/badge/arXiv-2612.02857-b31b1b.svg)](https://arxiv.org/abs/2612.02857)
<a href='https://huggingface.co/mjjung/SnapRecall-Full-4B'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Model%20-SnapRecall_Full-blue'></a>
<a href='https://huggingface.co/mjjung/SnapRecall-Axis-4B'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Model%20-SnapRecall_Axis-blue'></a>

> Real-time video assistants must understand ongoing events while recalling distant history under a fixed memory budget. Existing approaches retain or prune historical tokens, or compress them into a single evolving state, limiting either storage efficiency or selective access to past states. We present SnapRecall, a streaming VLM that preserves recent visual details through local attention and accumulates evicted tokens into a bounded bank of compact memory snapshots, each summarizing the stream up to its corresponding time. Each incoming token selectively reads these snapshots, and a learned gate fuses the resulting historical context with local attention. We further introduce a compact axis-aligned variant to reduce memory storage. SnapRecall matches or exceeds leading streaming VLMs in real-time perception and historical recall in OVO-Bench, using a smaller token budget, fewer training instructions, and substantially lower peak memory that remains constant over long streams. It also achieves strong results on StreamingBench, ProactiveVideoQA, and SPOT-Bench with promising proactive capabilities.


## Narration demo

[![SnapRecall captions a rabbit waking up, stretching and sniffing flowers](demo/preview.webp)](demo/narrated.mp4)

SnapRecall watches a 24-second clip and answers “What is happening now?” every
six seconds using the frames seen so far. The replay shows each caption over
the footage that prompted it and reads it aloud with synthesized speech.
[Watch with sound](demo/narrated.mp4) · [Read the captions](demo/narration.srt)

After installation, run the Full checkpoint on the example clip and
render a narrated video. Rendering requires FFmpeg with `flite`, `subtitles` and `libx264`.

```bash
python demo/narrate.py demo/bunny.mp4 --checkpoint checkpoints/SnapRecall-Full-4B --output narration.srt
python demo/render_narration.py demo/bunny.mp4 narration.srt narrated.mp4
```

The demo combines three excerpts from *Big Buck Bunny*, © 2008 Blender Foundation,
and replaces the original audio. [Film credits](https://peach.blender.org/about/) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Installation

From the repository root, create the `snaprecall` Conda environment. It includes
Python 3.11, FFmpeg and the build tools for Python extensions. The example uses
the CUDA 12.6 build of PyTorch 2.8 on Linux. Building FlashAttention from source
also requires a matching CUDA toolkit with `nvcc` on your path.

```bash
conda env create -f environment.yml
conda activate snaprecall
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

## Checkpoints

The release includes two 4B checkpoints trained on RealTimeVideo-Instruct-112K.
Download a bundle into its matching directory under `checkpoints/`. Each bundle
includes the processor and model code for its memory representation.

| Checkpoint | Memory representation |
|---|---|
| [SnapRecall-Full-4B](https://huggingface.co/mjjung/SnapRecall-Full-4B) | Full-matrix |
| [SnapRecall-Axis-4B](https://huggingface.co/mjjung/SnapRecall-Axis-4B) | Axis-aligned |

## Evaluation

Pass the checkpoint directory as `CKPT` to evaluate on OVO-Bench. The example
uses Full. To evaluate Axis, set `CKPT=checkpoints/SnapRecall-Axis-4B`.

```bash
CKPT=checkpoints/SnapRecall-Full-4B RESULT_PATH=outputs/snaprecall/ovo.json bash scripts/eval.sh
```

For OVO-Bench, place `ovo_bench_new.json` and `chunked_videos/` under
`datasets/OVO-Bench/`. Forward evaluation expects the official benchmark
checkout at `datasets/OVO-Bench/OVO-Bench/`. The evaluation launcher runs the Real-Time, Backward, and Forward splits.
It also supports EgoSchema, SPOT-Bench, StreamingBench and ProactiveVideoQA via
`EVAL_SPLITS="" EVAL_TASK=<task>`. The Video-MME evaluator is available as
`python -m evaluation.videomme.distributed_evaluate_videomme --help`.
For ProactiveVideoQA, place the official checkout at `external/ProactiveVideoQA/`
and install its video-loader dependency with `python -m pip install -r requirements_proactiveqa.txt`.

## Training

Place the training annotations and source videos under
`datasets/RealTimeVideo-Instruct-112K/` and the original Qwen3-VL-4B-Instruct
backbone under `checkpoints/Qwen/Qwen3-VL-4B-Instruct/`. The training launcher
defaults to the RealTimeVideo-Instruct mixture. Set `TRAIN_DATASETS` to a
registered dataset or a comma-separated mixture to override it.

```bash
OUTPUT_DIR=checkpoints/snaprecall_new_run bash scripts/train.sh
```

## Acknowledgments

This repository builds on Qwen3-VL and the [StreamTTT](https://github.com/zeyun-zhong/StreamTTT) training/evaluation pipeline.

## License

The code is licensed under Apache-2.0. Datasets and pretrained backbones retain their respective licenses. [Code license](LICENSE)

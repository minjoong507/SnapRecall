"""Generate timestamped captions from a video with a SnapRecall checkpoint."""

import argparse
import math
from pathlib import Path

import torch
from torchcodec.decoders import VideoDecoder
from transformers import AutoModelForCausalLM, AutoProcessor

from evaluation.confidence_trajectory import StreamState, advance_window, answer_probe, text_forward
from snaprecall.streaming.windowing import build_model_inputs, build_prompt_ids, prepare_video_only_inputs


FPS = 2
PROMPT = "What is happening now? Answer in one short sentence."


def timestamp(seconds):
    total_seconds, millis = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


@torch.inference_mode()
def narrate(model, processor, decoder, interval):
    origin = decoder.metadata.begin_stream_seconds
    duration = decoder.metadata.end_stream_seconds - origin
    samples = math.ceil(duration * FPS)
    prefix, question = build_prompt_ids(processor, PROMPT, model.device)
    state, _ = text_forward(model, StreamState(), prefix, is_generation=False)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else eos

    for first in range(0, samples, interval * FPS):
        stop = min(first + interval * FPS, samples)
        ticks = list(range(first, stop))
        frames = decoder.get_frames_played_at([origin + t / FPS for t in ticks]).data
        # A temporal patch needs two frames. Repeat the final observation at EOF.
        if len(ticks) % 2:
            frames = torch.cat((frames, frames[-1:]))
            ticks.append(ticks[-1])
        metadata = {"fps": FPS, "frames_indices": ticks, "total_num_frames": samples}
        video_kwargs = {
            "do_resize": True, "do_sample_frames": False,
            "size": {"shortest_edge": len(ticks) * 32**2,
                     "longest_edge": len(ticks) * 256 * 32**2},
        }
        visual = prepare_video_only_inputs(processor, frames, metadata, video_kwargs, model.device)
        window = build_model_inputs(visual["input_ids"], visual)
        window["pixel_values_videos"] = window["pixel_values_videos"].to(model.dtype)
        state, _ = advance_window(model, state, window, model.config.text_config.sliding_window)
        # Caption on a copy so the next interval inherits only the observed video.
        answer = answer_probe(model, state, question, eos_token_ids=eos_ids, max_new_tokens=48)
        caption = processor.tokenizer.decode(answer["token_ids"], skip_special_tokens=True)
        yield first / FPS, min(stop / FPS, duration), " ".join(caption.split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", default="checkpoints/SnapRecall-Full-4B")
    parser.add_argument("--interval", type=int, default=6, help="Seconds of video per caption.")
    parser.add_argument("--output", type=Path, required=True, help="Write SubRip (.srt) subtitles.")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be at least one second")
    if args.output.resolve() == args.video.resolve():
        parser.error("--output must differ from the input video")
    if not torch.cuda.is_available():
        parser.error("Inference requires a CUDA GPU")

    decoder = VideoDecoder(str(args.video))
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", device_map="cuda",
    ).eval()
    cues = []
    for start, end, caption in narrate(model, processor, decoder, args.interval):
        print(f"[{start:.1f}–{end:.1f}s] {caption}", flush=True)
        if caption:
            cues.append(f"{len(cues) + 1}\n{timestamp(start)} --> {timestamp(end)}\n{caption}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(cues), encoding="utf-8")


if __name__ == "__main__":
    main()

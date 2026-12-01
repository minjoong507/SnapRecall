"""Turn the subtitles from narrate.py into a replay with open captions and speech."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave


RATE = 16000


def sample_offset(timestamp):
    hours, minutes, seconds = timestamp.replace(",", ".").split(":")
    return round((int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * RATE)


def render(video, subtitles, output, ffmpeg):
    with tempfile.TemporaryDirectory() as tmp:
        # Use fixed filter filenames so user paths and generated text stay out of filter expressions.
        work = Path(tmp)
        shutil.copyfile(subtitles, work / "captions.srt")
        cues = (work / "captions.srt").read_text(encoding="utf-8").strip()
        if not cues:
            raise ValueError("The subtitle track contains no narration to render.")
        with wave.open(str(work / "voice.wav"), "wb") as track:
            track.setparams((1, 2, RATE, 0, "NONE", ""))
            for cue in cues.split("\n\n"):
                _, times, text = cue.split("\n", maxsplit=2)
                start, end = map(sample_offset, times.split(" --> "))
                if start < track.tell() or end <= start:
                    raise ValueError(f"Overlapping or empty subtitle interval: {times}")
                (work / "line.txt").write_text(text, encoding="utf-8")
                pcm = subprocess.check_output([
                    ffmpeg, "-v", "error", "-f", "lavfi", "-i", "flite=textfile=line.txt:voice=slt",
                    "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-",
                ], cwd=tmp)
                length = end - start
                speed = len(pcm) / (2 * length)
                if speed > 1:
                    pcm = subprocess.run([
                        ffmpeg, "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
                        "-i", "-", "-af", f"atempo={speed}", "-f", "s16le", "-",
                    ], input=pcm, stdout=subprocess.PIPE, check=True).stdout
                track.writeframes(b"\0\0" * (start - track.tell()))
                track.writeframes(pcm[:2 * length].ljust(2 * length, b"\0"))

        style = "FontName=DejaVu Sans,FontSize=14,Outline=0,Shadow=0,MarginV=10,MarginL=16,MarginR=16"
        filters = f"pad=ceil(iw/2)*2:ceil(ih*1.25/2)*2:0:0:color=0x17202a,subtitles=captions.srt:force_style='{style}'"
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            ffmpeg, "-nostdin", "-n", "-v", "error", "-i", str(video.resolve()), "-i", "voice.wav",
            "-map", "0:v:0", "-map", "1:a:0", "-vf", filters, "-c:v", "libx264",
            "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            str(output.resolve()),
        ], cwd=tmp, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("subtitles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg built with flite, libass and libx264.")
    args = parser.parse_args()
    render(args.video, args.subtitles, args.output, args.ffmpeg)

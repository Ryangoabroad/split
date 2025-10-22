#!/usr/bin/env python3
"""
Split MP3 files in a directory into two shorter segments (half / half).
Uses pydub if available, otherwise falls back to ffmpeg/ffprobe CLI.

Usage:
    python split_mp3_in_half.py --input_dir . --output_dir splits
"""
import argparse
import subprocess
from pathlib import Path
import shutil
import sys

def has_ffmpeg():
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

def duration_with_ffprobe(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe error: {proc.stderr.strip()}")
    return float(proc.stdout.strip())

def split_with_ffmpeg(path: Path, out1: Path, out2: Path):
    dur = duration_with_ffprobe(path)
    if dur <= 1.0:
        print(f"Skipping very short file: {path.name}")
        return
    mid = dur / 2.0
    # part 1: from 0 to mid seconds
    cmd1 = ["ffmpeg", "-y", "-i", str(path), "-t", f"{mid:.3f}", "-codec:a", "libmp3lame", "-b:a", "192k", str(out1)]
    # part 2: from mid to end
    cmd2 = ["ffmpeg", "-y", "-i", str(path), "-ss", f"{mid:.3f}", "-codec:a", "libmp3lame", "-b:a", "192k", str(out2)]
    subprocess.run(cmd1, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def split_with_pydub(path: Path, out1: Path, out2: Path):
    from pydub import AudioSegment
    audio = AudioSegment.from_file(str(path))
    dur_ms = len(audio)
    if dur_ms <= 1000:
        print(f"Skipping very short file: {path.name}")
        return
    mid = dur_ms // 2
    part1 = audio[:mid]
    part2 = audio[mid:]
    part1.export(str(out1), format="mp3", bitrate="192k")
    part2.export(str(out2), format="mp3", bitrate="192k")

def process_file(path: Path, out_dir: Path, use_pydub: bool, overwrite: bool):
    stem = path.stem
    out1 = out_dir / f"{stem}_part1.mp3"
    out2 = out_dir / f"{stem}_part2.mp3"
    if not overwrite and (out1.exists() or out2.exists()):
        print(f"Skipping (already exists): {path.name}")
        return
    try:
        if use_pydub:
            split_with_pydub(path, out1, out2)
        else:
            split_with_ffmpeg(path, out1, out2)
        print(f"Split: {path.name} -> {out1.name}, {out2.name}")
    except Exception as e:
        print(f"Failed to split {path.name}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Split MP3 files into two halves")
    parser.add_argument("--input_dir", "-i", default=".", help="Directory with mp3 files")
    parser.add_argument("--output_dir", "-o", default="splits", help="Directory to write split files")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    args = parser.parse_args()

    in_dir = Path(args.input_dir).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() == ".mp3"])
    if not files:
        print("No mp3 files found in", in_dir)
        return

    use_pydub = False
    try:
        import pydub  # noqa: F401
        use_pydub = True
    except Exception:
        if not has_ffmpeg():
            print("Neither pydub nor ffmpeg/ffprobe available. Install pydub or ffmpeg.")
            sys.exit(1)

    for p in files:
        process_file(p, out_dir, use_pydub, args.overwrite)

if __name__ == "__main__":
    main()
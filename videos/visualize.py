#!/usr/bin/env python3
"""
Courtesy of Claude. Simple script to overlay all the videos in videos/
and present a nice visualization of how the network learns.

blend_videos.py — Pixel-average N videos into one overlay.
Great for visualizing RL policy rollouts (e.g. LunarLander).

Usage:
    python blend_videos.py                        # blends all .mp4 in current dir
    python blend_videos.py ./rollouts             # blends all .mp4 in a folder
    python blend_videos.py v1.mp4 v2.mp4 v3.mp4  # explicit files
    python blend_videos.py ./rollouts --sort reward  # sort by reward (parsed from filename)
    python blend_videos.py ./rollouts --output viz.mp4 --width 600 --height 400 --fps 30
"""

import argparse
import glob
import os
import re
import subprocess
import sys


def find_videos(source: str, regexp: str|None =None) -> list[str]:
    """Auto-discover .mp4 files from a folder, or return explicit file list."""
    if os.path.isdir(source):
        videos = sorted(glob.glob(os.path.join(source, "*.mp4")))
        if not videos:
            sys.exit(f"No .mp4 files found in {source}")
        
        if regexp is not None:
            videos = [v for v in videos if re.match(regexp, v)]
            
        return videos
    else:
        if not os.path.exists(source):
            sys.exit(f"File not found: {source}")
        return [source]


def sort_by_reward(videos: list[str]) -> list[str]:
    """
    Sort by reward parsed from filename.
    Expects filenames like: episode_042_reward_287.5.mp4
    Falls back to alphabetical if no reward found.
    """
    def extract_reward(path):
        match = re.search(r"reward[_\-]?([\-\d.]+)", os.path.basename(path), re.IGNORECASE)
        return float(match.group(1)) if match else 0.0

    return sorted(videos, key=extract_reward)


def build_filter_complex(n: int, width: int, height: int, fps: int) -> str:
    """
    Build ffmpeg filter_complex string that:
    1. Scales all inputs to the same resolution/fps
    2. Blends them via running pixel average: p = (A*i + B) / (i+1)
    """
    scale_filters = [
        f"[{i}:v]scale={width}:{height},fps={fps},format=yuv420p,"
        f"tpad=stop=-1:stop_mode=add:color=0x000000[s{i}]"
        for i in range(n)
    ]
 
    if n == 1:
        return ";".join(scale_filters) + ";[s0]copy[out]"
 
    # Step 2: running pixel max
    blend_filters = []
    for i in range(1, n):
        src_a = "[s0]" if i == 1 else "[tmp]"
        src_b = f"[s{i}]"
        dst = "[out]" if i == n - 1 else "[tmp]"
        blend_filters.append(
            f"{src_a}{src_b}blend=all_expr='max(A,B)'{dst}"
        )

    return ";".join(scale_filters + blend_filters)


def blend_videos(
    videos: list[str],
    output: str,
    width: int,
    height: int,
    fps: int,
    dry_run: bool = False,
) -> None:
    n = len(videos)
    print(f"Blending {n} videos → {output}")
    for i, v in enumerate(videos):
        print(f"  [{i+1:>3}] {os.path.basename(v)}")

    inputs = []
    for v in videos:
        inputs += ["-i", v]

    filter_complex = build_filter_complex(n, width, height, fps)

    cmd = (
        ["ffmpeg", "-y"]
        + inputs
        + [
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "fast",
            output,
        ]
    )

    if dry_run:
        print("\nDry run — ffmpeg command:")
        print(" ".join(cmd))
        return

    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"\nDone! Output: {output}")
    else:
        sys.exit(f"ffmpeg failed with exit code {result.returncode}")


def main():
    parser = argparse.ArgumentParser(description="Pixel-average N videos into one.")
    parser.add_argument(
        "sources",
        nargs="*",
        default=["."],
        help="Folder containing .mp4 files, or explicit .mp4 file paths (default: current dir)",
    )
    parser.add_argument("--output", "-o", default="blended.mp4", help="Output filename")
    parser.add_argument("--width", "-W", type=int, default=600, help="Output width (default: 600)")
    parser.add_argument("--height", "-H", type=int, default=400, help="Output height (default: 400)")
    parser.add_argument("--fps", type=int, default=30, help="Output FPS (default: 30)")
    parser.add_argument("--sort", choices=["name", "reward"], default="name", help="Sort order")
    parser.add_argument("--regexp", default=None, help="Choose only mp4 files that match this regex.")
    parser.add_argument("--dry-run", action="store_true", help="Print ffmpeg command without running")

    args = parser.parse_args()

    # Collect videos
    if len(args.sources) == 1 and os.path.isdir(args.sources[0]):
        videos = find_videos(args.sources[0], args.regexp)
    else:
        videos = []
        for src in args.sources:
            videos += find_videos(src, args.regexp) if os.path.isdir(src) else [src]

    if not videos:
        sys.exit("No videos found.")

    # Sort
    if args.sort == "reward":
        videos = sort_by_reward(videos)
        print("Sorted by reward (ascending).")

    blend_videos(videos, args.output, args.width, args.height, args.fps, args.dry_run)


if __name__ == "__main__":
    main()
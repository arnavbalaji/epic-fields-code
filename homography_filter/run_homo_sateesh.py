import os
import json
import shutil
import tempfile
import argparse
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import calc_graph, graph2fpaths
from filter_parallel import make_homography_loader, _build_base_parser


def parse_args():
    parser = argparse.ArgumentParser(
        parents=[_build_base_parser()], add_help=True,
        description="Homography filter that excludes manipulation-sequence frames.",
    )
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of parallel worker threads for SIFT extraction.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore and overwrite any existing SIFT cache files.")
    parser.add_argument("--global_json", type=str, default=None,
                        help="Path to global_start_end_frames.json. Frames in [IL_start, IL_end] "
                             "for each demo will be excluded from the homography filter input.")
    parser.add_argument("--drop_man_frames", action="store_true",
                        help="If set (and --global_json is provided), exclude manipulation-sequence "
                             "frames [IL_start, IL_end] from the filter input.")
    return parser.parse_args()


def build_forbidden_frames(global_json_path):
    """Return set of frame filenames (e.g. '003615.png') spanning manipulation sequences.

    Only MANIPULATION demos are forbidden; navigation demos must remain so the
    homography filter has the parallax frames it needs. Roles come from
    metadata.json (keys 'man'/'nav') beside global_start_end_frames.json. The
    committed loop forbade EVERY demo (nav included), which starved the filter to
    ~200 frames instead of ~3800 -- fixed here to forbid man-only.
    """
    with open(global_json_path) as f:
        data = json.load(f)
    man_demos = None
    meta_path = os.path.join(os.path.dirname(os.path.abspath(global_json_path)), "metadata.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if isinstance(meta, dict) and "man" in meta:
            man_demos = set(meta["man"])
    forbidden = set()
    for demo_key, frames in data.items():
        if man_demos is not None and demo_key not in man_demos:
            continue
        il_start, il_end = frames[2], frames[-1]
        for n in range(il_start, il_end + 1):
            forbidden.add(f"{n:06d}.png")
    return forbidden


if __name__ == '__main__':
    cv2.setRNGSeed(0)
    args = parse_args()

    tmp_dir = None
    try:
        if args.global_json is not None and args.drop_man_frames:
            forbidden = build_forbidden_frames(args.global_json)
            all_frames = sorted(
                f for f in os.listdir(args.src)
                if os.path.isfile(os.path.join(args.src, f))
            )
            kept = [f for f in all_frames if f not in forbidden]
            print(f"Excluding {len(all_frames) - len(kept)} manipulation frames "
                  f"({len(kept)}/{len(all_frames)} kept for homography filter)")

            tmp_dir = tempfile.mkdtemp(prefix="homo_filter_")
            for fname in kept:
                os.symlink(
                    os.path.abspath(os.path.join(args.src, fname)),
                    os.path.join(tmp_dir, fname),
                )
            # Reuse existing SIFT cache from original src to avoid recomputation
            orig_cache = os.path.join(args.src, ".sift_cache")
            if os.path.isdir(orig_cache):
                os.symlink(os.path.abspath(orig_cache), os.path.join(tmp_dir, ".sift_cache"))

            args.src = tmp_dir

        homographies = make_homography_loader(args, workers=args.workers, no_cache=args.no_cache)
        graph = calc_graph(homographies, **{k: v for k, v in vars(args).items()
                                            if k not in ('workers', 'no_cache', 'global_json', 'drop_man_frames')})
        fpaths_filtered = graph2fpaths(graph)
        lines = [os.path.basename(v) + '\n' for v in fpaths_filtered]
        dir_name = os.path.dirname(args.dst_file)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name)
        with open(args.dst_file, 'w') as fp:
            fp.writelines(lines)

    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

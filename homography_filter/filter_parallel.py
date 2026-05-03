import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from glob import glob
import numpy as np
from collections import defaultdict
import time

from lib import *
from argparser import parse_args as _parse_args
import cv2
import argparse


def parse_args():
    parser = argparse.ArgumentParser(parents=[_build_base_parser()], add_help=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel worker threads for SIFT extraction. Default: 16",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore and overwrite any existing SIFT cache files.",
    )
    return parser.parse_args()


def _build_base_parser():
    """Re-create the base argument parser from argparser.py without help, for use as parent."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--src", type=str)
    p.add_argument("--dst_file", type=str)
    p.add_argument("--overlap", default=0.9, type=float)
    p.add_argument("--frame_range_min", default=0, type=int)
    p.add_argument("--frame_range_max", default=None, type=int)
    p.add_argument("--filtering_scale", default=4, type=int)
    p.add_argument("-f", type=str, default=None)
    return p


def load_or_compute_features(fpath, images_obj, cache_dir, no_cache):
    """Load SIFT features from disk cache, or compute and save them."""
    cache_file = cache_dir / (Path(fpath).stem + ".npz")

    # Always load the image so calc_graph's clear_cache logic (del images.images[k]) works.
    # Each fpath is unique across threads so concurrent dict writes are safe in CPython.
    im = images_obj[fpath]

    if not no_cache and cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        kp_data = data["kp"]   # shape (N, 7): x, y, size, angle, response, octave, class_id
        des = data["des"]
        kp = [cv2.KeyPoint(float(r[0]), float(r[1]), float(r[2]),
                           float(r[3]), float(r[4]), int(r[5]), int(r[6]))
              for r in kp_data]
        return fpath, kp, des, True  # True = cache hit

    sift = cv2.SIFT_create()  # per-thread instance; cv2.SIFT_create() is not thread-safe to share
    kp, des = sift.detectAndCompute(im, None)

    if kp:
        kp_data = np.array(
            [[k.pt[0], k.pt[1], k.size, k.angle, k.response, k.octave, k.class_id]
             for k in kp],
            dtype=np.float32,
        )
    else:
        kp_data = np.zeros((0, 7), dtype=np.float32)
        des = np.zeros((0, 128), dtype=np.float32)

    np.savez_compressed(cache_file, kp=kp_data, des=des)
    return fpath, kp, des, False  # False = computed fresh


def prefetch_features(features_obj, fpaths, n_workers, cache_dir, no_cache):
    """Pre-populate features_obj.features for all fpaths in parallel."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Count how many are already cached
    if not no_cache:
        n_cached = sum(1 for fp in fpaths if (cache_dir / (Path(fp).stem + ".npz")).exists())
        if n_cached > 0:
            print(f"Using cached SIFT features for {n_cached}/{len(fpaths)} images.")

    hits = 0
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_to_fpath = {
            executor.submit(load_or_compute_features, fp, features_obj.images, cache_dir, no_cache): fp
            for fp in fpaths
        }
        with tqdm(total=len(fpaths), desc="SIFT prefetch", unit="img") as pbar:
            for future in as_completed(future_to_fpath):
                fp, kp, des, from_cache = future.result()
                features_obj.features[fp] = (kp, des)
                if from_cache:
                    hits += 1
                pbar.update(1)

    computed = len(fpaths) - hits
    print(f"SIFT prefetch done: {hits} loaded from cache, {computed} computed.")


def make_homography_loader(args, workers=16, no_cache=False):
    images = Images(args.src, scale=args.filtering_scale)
    fpaths = images.imreader.fpaths
    print(f'Found {len(fpaths)} images.')
    print(f'Filtering scale: {args.filtering_scale}x (images resized to 1/{args.filtering_scale} before SIFT).')
    features = Features(images)
    matches = Matches(features)
    homographies = Homographies(images, features, matches)

    cache_dir = Path(args.src) / ".sift_cache"
    prefetch_features(features, fpaths, n_workers=workers, cache_dir=cache_dir, no_cache=no_cache)

    return homographies


def save(fpaths_filtered, args):
    imreader = ImageReader(src=args.src)
    dir_dst = args.dir_dst
    dir_images = os.path.join(dir_dst, 'images')
    extract_frames(dir_images, fpaths_filtered, imreader)
    save_as_video(os.path.join(dir_dst, 'video'), fpaths_filtered, imreader)


if __name__ == '__main__':
    cv2.setRNGSeed(0)
    args = parse_args()
    homographies = make_homography_loader(args, workers=args.workers, no_cache=args.no_cache)
    graph = calc_graph(homographies, **{k: v for k, v in vars(args).items()
                                        if k not in ('workers', 'no_cache')})
    fpaths_filtered = graph2fpaths(graph)
    lines = [os.path.basename(v) + '\n' for v in fpaths_filtered]
    dir_name = os.path.dirname(args.dst_file)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    with open(args.dst_file, 'w') as fp:
        fp.writelines(lines)

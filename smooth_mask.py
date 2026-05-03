#!/usr/bin/env python3
import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

import argparse

parser = argparse.ArgumentParser(description="Smooth binary masks with Gaussian blur")
parser.add_argument("--input_dir", required=True, help="Path to input mask directory (binary masks)")
parser.add_argument("--output_dir", required=True, help="Where to save smoothed masks")
parser.add_argument("--kernel_size", type=int, default=11, help="Gaussian kernel size (odd number, e.g., 5, 9, 11)")
parser.add_argument("--sigma", type=float, default=5.0, help="Gaussian sigma")
parser.add_argument("--soft", action="store_true", help="Keep soft mask (float 0–255) instead of re-binarizing")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

mask_paths = sorted(glob(os.path.join(args.input_dir, "*.png")) + glob(os.path.join(args.input_dir, "*.jpg")))

for path in tqdm(mask_paths, desc="Smoothing masks"):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: could not read {path}")
        continue

    # Normalize to [0,1]
    mask_f = mask.astype(np.float32) / 255.0

    # Gaussian blur
    blurred = cv2.GaussianBlur(mask_f, (args.kernel_size, args.kernel_size), args.sigma)

    if args.soft:
        smoothed = np.clip(blurred * 255, 0, 255).astype(np.uint8)
    else:
        # Re-binarize (threshold at 0.5 after blur)
        smoothed = (blurred > 0.5).astype(np.uint8) * 255

    out_path = os.path.join(args.output_dir, os.path.basename(path))
    cv2.imwrite(out_path, smoothed)

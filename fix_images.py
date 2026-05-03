import os
import cv2
from glob import glob

input_dir = "outputs_test_depth/frames"

for file_path in sorted(glob(os.path.join(input_dir, "*.png"))):
    filename = os.path.basename(file_path)
    num_str = os.path.splitext(filename)[0]  # e.g., "000011"
    num_int = int(num_str)

    # Load (BGR) and convert to RGB
    img = cv2.imread(file_path)
    if img is None:
        print(f"Warning: could not read {file_path}")
        continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Save JPEG with correct name and padding
    new_name = f"frame_{num_int:010d}.jpg"
    new_path = os.path.join(input_dir, new_name)
    cv2.imwrite(new_path, img_rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Remove old PNG
    os.remove(file_path)

    print(f"Converted {file_path} → {new_path}")

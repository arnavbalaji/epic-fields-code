import pycolmap

reconstruction_dir = "outputs_successful_home/demo/colmap/sparse/0" # e.g., "colmap_output/sparse/0"

# Load the entire reconstruction
reconstruction = pycolmap.Reconstruction(reconstruction_dir)

print(len(reconstruction.images))  # Number of images in the reconstruction
# for image_id, image in reconstruction.images.items():
#     print(f"  Image ID: {image_id}")
#     print(f"    Name: {image.name}")
#    print(f"    Camera ID: {image.camera_id}")
#    print(f"    Quaternion (QW, QX, QY, QZ): {image.qvec}") # Extrinsic rotation
#   print(f"    Translation (TX, TY, TZ): {image.tvec}") # Extrinsic translation
 #   print("-" * 20)


colmap model_converter --input_path outputs_test_depth/sparse/0 --output_path test_depth_pcd --output_type PLY
#!/bin/bash
start=`date +%s`

WORK_DIR=$1
CAMERA_MODEL=$2  # OPENCV or OPENCV_FISHEYE
GPU_IDX=0

IMGS_DIR=${3:-$WORK_DIR/frames}
OUT_DIR=${WORK_DIR}/colmap

DB_PATH=${OUT_DIR}/database.db
SPARSE_DIR=${OUT_DIR}/sparse

mkdir -p ${OUT_DIR}
mkdir -p ${SPARSE_DIR}
    # --ImageReader.camera_model $CAMERA_MODEL \

#SIMPLE_PINHOLE
$CONDA_PREFIX/bin/colmap feature_extractor    \
    --database_path ${DB_PATH} \
    --ImageReader.single_camera 1     \
    --SiftExtraction.use_gpu 1 \
    --SiftExtraction.gpu_index $GPU_IDX \
    --image_path $IMGS_DIR \
    --image_list_path $WORK_DIR/homo90.txt  \
    --ImageReader.camera_model PINHOLE \
    --ImageReader.camera_params "1507.21, 1508.42, 960, 540"
   # --ImageReader.camera_params "1354.6640625, 1352.59326171875, 301.4166259765625, 533.4563598632812"


#  intrinsic[i, 0, 0] = 523.996 * (original_coords[i, 2] / original_coords[i, 4])
#             intrinsic[i, 1, 1] = 524.49 * (original_coords[i, 3] / original_coords[i, 5])
$CONDA_PREFIX/bin/colmap sequential_matcher \
     --database_path ${DB_PATH} \
     --SequentialMatching.loop_detection 1 \
     --TwoViewGeometry.min_inlier_ratio 0.1 \
     --TwoViewGeometry.min_num_inliers 10 \
     --SequentialMatching.vocab_tree_path vocab_bins/vocab_tree_flickr100K_words32K.bin 

# $CONDA_PREFIX/bin/colmap exhaustive_matcher \
#      --database_path ${DB_PATH} \
#      --SiftMatching.use_gpu 1 \
#      --SiftMatching.gpu_index $GPU_IDX \
#      --TwoViewGeometry.min_inlier_ratio 0.1 \
#      --TwoViewGeometry.min_num_inliers 10 \
 
$CONDA_PREFIX/bin/colmap mapper     \
    --database_path ${DB_PATH}     \
    --image_path $IMGS_DIR    \
    --output_path ${SPARSE_DIR} \
    --image_list_path $WORK_DIR/homo90.txt \
    --Mapper.init_min_num_inliers 50 \
    --Mapper.init_min_tri_angle 2 \
    --Mapper.init_max_forward_motion 0.99 \
    --Mapper.ba_refine_focal_length 0 \
    --Mapper.ba_refine_principal_point 0 \
    --Mapper.ba_refine_extra_params 0
    #     #--Mapper.ba_global_use_pba 1 \
    #--Mapper.ba_global_pba_gpu_index 0 1 \


end=`date +%s`

runtime=$(((end-start)/60))
echo "$runtime minutes"

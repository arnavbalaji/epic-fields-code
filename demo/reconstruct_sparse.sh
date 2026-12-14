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

# ★ THREAD CAP (2026-10-19). COLMAP defaults to every core it can see. MEASURED on this box:
#   `sequential_matcher` took 57 of 64 cores and drove the load average to 67 -- on a SHARED
#   machine, with another user working. COLMAP_NUM_THREADS caps every stage below; it only
#   changes wall-clock, never the reconstruction. Set it to -1 for COLMAP's old behaviour.
COLMAP_NUM_THREADS="${COLMAP_NUM_THREADS:-16}"
# ★ COLMAP's own --*.num_threads is NOT sufficient. MEASURED: with
#   --FeatureMatching.num_threads 16 the CPU matcher still took 56 cores, because the
#   brute-force SIFT matching underneath runs through Eigen/OpenMP/BLAS, whose pools are
#   sized from the environment and ignore COLMAP's setting. Cap both.
if [ "${COLMAP_NUM_THREADS}" != "-1" ]; then
  export OMP_NUM_THREADS="${COLMAP_NUM_THREADS}"
  export OPENBLAS_NUM_THREADS="${COLMAP_NUM_THREADS}"
  export MKL_NUM_THREADS="${COLMAP_NUM_THREADS}"
  export NUMEXPR_NUM_THREADS="${COLMAP_NUM_THREADS}"
  export VECLIB_MAXIMUM_THREADS="${COLMAP_NUM_THREADS}"
fi
echo "[colmap] num_threads=${COLMAP_NUM_THREADS} (+ OMP/BLAS pools; COLMAP_NUM_THREADS=-1 = all cores)"
    # --ImageReader.camera_model $CAMERA_MODEL \

# ★★★★★ OBJECT MASKING AT FEATURE EXTRACTION (2026-11-03). THE GHOST-OBJECT FIX.
#   The user reported "an artifact in the scene splat where the object is supposed to be when
#   the robot picks it up" -- a GHOST BOTTLE left on the table after the real one is lifted.
#   MEASURED on the shipped real tree: 38797 of 298856 triangulated observations (12.98%) land
#   where the object mask is BLACK, against the ~3.4% of frame area the object occupies, i.e.
#   it is 3.8x OVER-represented (it is the highest-contrast thing on a plain table, so SIFT
#   loves it).
#   ⇒ THE MECHANISM: COLMAP seeds ~13% of its points on the object -> the splat initialises
#     Gaussians there -> `sampling_masks_path` then excludes exactly those pixels from the LOSS,
#     so those Gaussians are NEVER SUPERVISED and simply persist with whatever they were
#     initialised to. **MASKING THE LOSS DOES NOT REMOVE GEOMETRY; IT ONLY STOPS CORRECTING IT.**
#     A loss mask without a matching INIT mask is worse than no mask at all.
#   COLMAP's convention: for image `000000.png` it reads `<mask_path>/000000.png.png` and
#   extracts NO features where the mask is BLACK. run_scene_gsplat_with_gsam.py already builds
#   exactly that symlink farm at <WORK_DIR>/masks and its own comment says it is there because
#   "COLMAP feature_extractor reads masks from <colmap_out_path>/masks/" -- but nothing ever
#   passed the flag, so the farm was built and read by nobody.
#   ★ WHY THE FLAG IS HERE AND NOT IN two_stage_scene_colmap.py: that script has its own
#     feature_extractor call and I patched it first, but THIS file is the one the scene step
#     actually runs (run_scene_gsplat_with_gsam.py -> demo/reconstruct_sparse.sh). Same
#     "the feature exists in the copy that is not running" trap this project keeps hitting.
#   ★ COLMAP_OBJECT_MASKS=0 turns it off. Masking removes the most textured thing on the table,
#     so if close-up manipulation frames stop registering, that is the first thing to try.
MASK_DIR="$WORK_DIR/masks"
MASK_ARGS=()
if [ "${COLMAP_OBJECT_MASKS:-1}" = "1" ] && [ -d "$MASK_DIR" ]; then
  N_MASKS=$(ls "$MASK_DIR" 2>/dev/null | wc -l)
  if [ "$N_MASKS" -gt 0 ]; then
    MASK_ARGS=(--ImageReader.mask_path "$MASK_DIR")
    echo "[colmap] ★ object masking ON: $N_MASKS masks at $MASK_DIR"
    echo "[colmap]   NO features will be extracted on the object, so COLMAP cannot seed points"
    echo "[colmap]   on it and the splat cannot learn it as static scene content (no ghost)."
  else
    echo "[colmap] ★ $MASK_DIR EXISTS BUT IS EMPTY -- features WILL be extracted on the object."
  fi
elif [ "${COLMAP_OBJECT_MASKS:-1}" != "1" ]; then
  echo "[colmap] ★ COLMAP_OBJECT_MASKS=0 -- object masking DISABLED by request. The scene splat"
  echo "[colmap]   will likely learn a GHOST of the object. This is only correct if the capture"
  echo "[colmap]   has no object to remove."
else
  echo "[colmap] ★ NO MASK DIR at $MASK_DIR -- features WILL be extracted on the object, so"
  echo "[colmap]   COLMAP will seed points on it and the splat will learn it as static scene"
  echo "[colmap]   content (a GHOST object). Expected only if this capture has no segmentation."
fi

#SIMPLE_PINHOLE
# ---- camera announcement (momasplat) ----
if [ -z "${COLMAP_CAM_PARAMS:-}" ]; then
  echo "[reconstruct_sparse] WARNING: COLMAP_CAM_PARAMS is unset, so COLMAP will use the built-in"
  echo "[reconstruct_sparse]   default 1507.21, 1508.42, 960, 540 -- that is ONE specific robot camera"
  echo "[reconstruct_sparse]   and almost certainly not this capture's. A 3.1% focal error cost 4.9 dB of"
  echo "[reconstruct_sparse]   scene quality and 16 h of training here. Running reconstruct through the"
  echo "[reconstruct_sparse]   momasplat CLI sets it from your intrinsics."
else
  echo "[reconstruct_sparse] camera: ${COLMAP_CAM_PARAMS}"
fi
$CONDA_PREFIX/bin/colmap feature_extractor    \
    --database_path ${DB_PATH} \
    --ImageReader.single_camera 1     \
    --FeatureExtraction.use_gpu 0 \
    --FeatureExtraction.gpu_index $GPU_IDX \
    --image_path $IMGS_DIR \
    --image_list_path $WORK_DIR/homo90.txt  \
    --ImageReader.camera_model PINHOLE \
    --ImageReader.camera_params "${COLMAP_CAM_PARAMS:-1507.21, 1508.42, 960, 540}" \
    "${MASK_ARGS[@]}" \
    --FeatureExtraction.num_threads ${COLMAP_NUM_THREADS}

# ★★★★★ STOP IF FEATURE EXTRACTION DID NOT SUCCEED. This script has no `set -e`, so before
#   2026-12-11 a feature_extractor that ABORTED (core dumped) was followed straight into
#   matching and mapping, and the script still exited 0 -- the caller saw success and an empty
#   sparse/ dir. MEASURED: a missing $WORK_DIR/homo90.txt makes COLMAP abort with
#   "Check failed: (file).is_open()", and the run reported COLMAP_RC=0 twenty-five seconds
#   later having produced nothing. Matching cannot work without a populated database, so there
#   is nothing to salvage by continuing.
_EXTRACT_RC=$?
if [ "$_EXTRACT_RC" != "0" ]; then
  echo "[colmap] ★★ FEATURE EXTRACTION FAILED (rc=$_EXTRACT_RC). STOPPING."
  echo "[colmap]   Everything after this needs the database it did not finish writing, so"
  echo "[colmap]   continuing would produce an EMPTY sparse/ and still look like success."
  if [ ! -f "$WORK_DIR/homo90.txt" ]; then
    echo "[colmap]   CAUSE: the image list is MISSING at $WORK_DIR/homo90.txt."
    echo "[colmap]   COLMAP aborts on it rather than warning. run_homography writes it; if you"
    echo "[colmap]   are reusing another tree's frames, symlink that tree's homo90.txt in."
  else
    echo "[colmap]   The image list IS present ($WORK_DIR/homo90.txt), so this is something"
    echo "[colmap]   else -- read the colmap output above. rc=127 means the binary was not"
    echo "[colmap]   found at all (wrong conda env)."
  fi
  exit "$_EXTRACT_RC"
fi
   # --ImageReader.camera_params "1354.6640625, 1352.59326171875, 301.4166259765625, 533.4563598632812"


#  intrinsic[i, 0, 0] = 523.996 * (original_coords[i, 2] / original_coords[i, 4])
#             intrinsic[i, 1, 1] = 524.49 * (original_coords[i, 3] / original_coords[i, 5])
# ★★★★★ LOOP DETECTION, AND WHY IT IS NOT OPTIONAL WHEN THE CAPTURE IS SEVERAL CLIPS.
#   `sequential_matcher` matches only TEMPORALLY ADJACENT frames. A capture staged as one clip
#   reconstructs fine; a capture staged as N clips concatenated into one frame sequence has
#   NOTHING matching across the joins, so COLMAP returns one disconnected model PER CLIP GROUP.
#   MEASURED 2026-10-23 on a 17-demo sim staging (15 nav clips over p1/p2/p3 + 2 manipulation
#   demos): COLMAP produced **10 models**. The winner held 1186 images and was p2/p3 nav ONLY;
#   p1 nav was a separate 500-image model; and the two MANIPULATION demos -- the ones you
#   actually generate -- landed in a 125-image fragment with ONE frame each, which
#   `_promote_best_sparse_model` then discarded for being small. The scene step reported success
#   and `--step poses` then said "demo_8 has NO registered frame in [170,623]".
#   ★ The live sim scene model proves fusion is achievable: 1425 images, 95 per clip, all 15
#     clips and all three viewpoints in ONE model.
#   ⇒ Loop detection (vocab-tree) is what links frames that are far apart in time but close in
#     space, which is exactly the cross-clip link. ON by default when a vocab tree is available;
#     COLMAP_LOOP_DETECTION=0 restores the old behaviour.
#   ★★ AND THE TREE MUST BE A **faiss** INDEX, NOT A LEGACY FLANN ONE. COLMAP switched in
#      May 2025 and 4.0.4 does not read the old format -- it ABORTS (rc=134, SIGABRT) in
#      about a second with "Failed to read faiss index". MEASURED 2026-10-24 on this box's
#      `vocab_tree_32K.bin`, which is a legacy tree. So existence is NOT enough to test, and a
#      default of ON would kill the whole scene step for anyone holding an old tree -- worse
#      than the fragmentation it is meant to prevent. Loop detection is therefore OPT-IN:
#      set COLMAP_VOCAB_TREE to a faiss tree, and it turns itself on.
VOCAB_TREE_PATH="${COLMAP_VOCAB_TREE:-}"
if [ -n "$VOCAB_TREE_PATH" ] && [ -f "$VOCAB_TREE_PATH" ]; then
  LOOP_DETECTION="${COLMAP_LOOP_DETECTION:-1}"
else
  LOOP_DETECTION=0
  if [ -n "$VOCAB_TREE_PATH" ]; then
    echo "[colmap] COLMAP_VOCAB_TREE=$VOCAB_TREE_PATH does not exist -- loop detection OFF."
  else
    echo "[colmap] no COLMAP_VOCAB_TREE set -- loop detection OFF (sequential matching only)."
  fi
  echo "[colmap] ★ A CAPTURE STAGED AS SEVERAL CLIPS CAN FRAGMENT into one model per clip:"
  echo "[colmap]   sequential matching never links frames across a clip join. If --step poses"
  echo "[colmap]   then says a demo has NO registered frame, that is this. Supply a faiss"
  echo "[colmap]   vocabulary tree via COLMAP_VOCAB_TREE, or stage one viewpoint at a time."
fi
echo "[colmap] sequential matching, loop_detection=$LOOP_DETECTION vocab_tree=$VOCAB_TREE_PATH"

$CONDA_PREFIX/bin/colmap sequential_matcher \
     --FeatureMatching.use_gpu 0 \
     --database_path ${DB_PATH} \
     --SequentialMatching.loop_detection ${LOOP_DETECTION} \
     ${VOCAB_TREE_PATH:+--SequentialMatching.vocab_tree_path ${VOCAB_TREE_PATH}} \
     --TwoViewGeometry.min_inlier_ratio 0.1 \
     --TwoViewGeometry.min_num_inliers 10 \
     --FeatureMatching.num_threads ${COLMAP_NUM_THREADS} \
     --SequentialMatching.num_threads ${COLMAP_NUM_THREADS} \

# $CONDA_PREFIX/bin/colmap exhaustive_matcher \
#      --database_path ${DB_PATH} \
#      --SiftMatching.use_gpu 1 \
#      --SiftMatching.gpu_index $GPU_IDX \
#      --TwoViewGeometry.min_inlier_ratio 0.1 \
#      --TwoViewGeometry.min_num_inliers 10 \
 
# COLMAP_SKIP_MAPPER=1: we have GT camera poses from proprioception, so the incremental mapper --
# whose entire job is to RECOVER poses, and which costs ~55 min against ~10 for matching -- is
# skipped and scratchpad/gt_pose_triangulate.py triangulates points against the known poses instead.
if [ "${COLMAP_SKIP_MAPPER:-0}" = "1" ]; then
  echo "COLMAP_SKIP_MAPPER=1 -> skipping incremental mapper (GT poses will be used)"
else
$CONDA_PREFIX/bin/colmap mapper     \
    --database_path ${DB_PATH}     \
    --image_path $IMGS_DIR    \
    --output_path ${SPARSE_DIR} \
    --Mapper.image_list_path $WORK_DIR/homo90.txt \
    --Mapper.init_min_num_inliers 50 \
    --Mapper.init_min_tri_angle 2 \
    --Mapper.init_max_forward_motion 0.99 \
    --Mapper.num_threads ${COLMAP_NUM_THREADS} \
    --Mapper.ba_refine_focal_length ${COLMAP_REFINE_FOCAL:-0} \
    --Mapper.ba_refine_principal_point 0 \
    --Mapper.ba_refine_extra_params 0
    #     #--Mapper.ba_global_use_pba 1 \
    #--Mapper.ba_global_pba_gpu_index 0 1 \
fi


end=`date +%s`

runtime=$(((end-start)/60))
echo "$runtime minutes"

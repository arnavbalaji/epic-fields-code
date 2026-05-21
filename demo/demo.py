import json
import sys
import os
import os.path as osp
from pathlib import Path
import subprocess
import logging
import pycolmap
import random 
random.seed(52)

def get_frame_strings_in_between(start, end):
    fmt = '{:06d}.png'
    frame_strs = []
    for i in range(start, end + 1):
        frame_strs.append(fmt.format(i))
    return frame_strs
#points_colmap_400_frames.ply

def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', type=str)
    parser.add_argument('--out_dir', type=str, default='outputs/demo/',
                        help='Output directory for the pipeline')
    parser.add_argument("--start_end_frames", type=str, required=False, default=None,
                        help="Start and end frames")
    parser.add_argument("--nav_demo", type=str, nargs='+', required=False, default=None,
                        help="Navigation demo(s); one or more demo keys")
    parser.add_argument("--skip_demos", type=str, nargs='+', required=False, default=None,
                        help="Demo keys to fully exclude from COLMAP. Their entire span "
                             "(per global_start_end_frames.json) is removed from homo90.txt "
                             "and add_frames re-adds nothing for them.")
    parser.add_argument("--pre_il_lo_offset", type=int, default=150,
                        help="add_frames pre-IL window lower offset: keep_lo = il_start - this")
    parser.add_argument("--pre_il_hi_offset", type=int, default=50,
                        help="add_frames pre-IL window upper offset: keep_hi = il_start + this")
    parser.add_argument("--frame_step", type=int, default=2,
                        help="add_frames sampling step within the pre-IL keep window (nav demos)")
    parser.add_argument("--man_frames_per_demo", type=int, default=4,
                        help="add_frames picks this many evenly-spaced frames "
                             "per man demo within [il_start - pre_il_lo_offset, il_start - 1] "
                             "clamped to the demo's own span. Replaces stride sampling "
                             "for man demos so each manipulation contributes a fixed "
                             "small number of pre-IL context frames to COLMAP.")
    parser.add_argument("--max_homo_frames", type=int, default=1200,
                        help="If homo90.txt has more than this many lines after "
                             "add_frames + remove_list, print a warning. Set to 0 "
                             "to disable the check.")
    parser.add_argument("--opt_cam", action='store_true', help="Optimize camera intrinsics during sparse reconstruction")
    parser.add_argument("--homo_overlap", type=float, default=0.98, help="Overlap threshold for homography filtering")
    parser.add_argument("--longside", type=int, default=480, help="Long side resolution for extracted frames")
    parser.add_argument('--shared_frames_dir', type=str, default=None,
                        help='If set, extract/read frames from this directory instead of {out_dir}/frames/')
    parser.add_argument('--parallel', action='store_true',
                        help='Use parallel homography filter (filter_parallel.py) with SIFT caching')
    parser.add_argument('--remove_list', type=str, default=None,
                        help='Path to txt file of frame filenames to remove from homo90.txt before COLMAP')
    return parser.parse_args()


def setup_logger(name, log_file, level=logging.DEBUG):
    """To setup as many loggers as you want"""

    handler = logging.FileHandler(log_file, mode='a')
    formatter = logging.Formatter('%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
                         datefmt='%Y-%m-%d %H:%M:%S')
    handler.setFormatter(formatter)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger


class PipelineExecutor:
    """
    Output structure we need are:

    <out_dir>/
        pipeline.log
        sparse.log
        register.log
        dense_pcd.log
        colmap/
            sparse/{max_model_id}/{cameras.bin,points.bin,images.bin}
            registered/{cameras.bin,points.bin,images.bin}
            dense/dense.ply
    """

    def __init__(self,
                 video_path: str,
                 out_dir: str,
                 longside: int = 512,
                 camera_model: str = 'OPENCV',
                 make_log_and_dirs=True,
                 start_end_frames = None,
                 nav_demo=None, opt_cam=False, homo_overlap=0.98,
                 shared_frames_dir=None, parallel=False, remove_list=None,
                 skip_demos=None,
                 pre_il_lo_offset=150, pre_il_hi_offset=50, frame_step=2,
                 man_frames_per_demo=4, max_homo_frames=1200,
                 ):
        """
        Args:
            video_path: path to the video
            camera_model: See Colmap doc
            longside: this controls the frame resolution for the extracted frames
        """
        self.worker_dir = Path(out_dir)
        self.video_file = video_path
        self.camera_model = camera_model
        self.longside = longside
        self.nav_demo = nav_demo
        self.skip_demos = skip_demos
        self.pre_il_lo_offset = pre_il_lo_offset
        self.pre_il_hi_offset = pre_il_hi_offset
        self.frame_step = frame_step
        self.man_frames_per_demo = man_frames_per_demo
        self.max_homo_frames = max_homo_frames
        self.opt_cam = opt_cam
        self.homo_overlap = homo_overlap
        self.parallel = parallel

        if shared_frames_dir is not None:
            self.frames_dir = Path(shared_frames_dir)
        else:
            self.frames_dir = self.worker_dir / 'frames'
        self.homo_path = self.worker_dir / 'homo90.txt'
        self.colmap_dir = self.worker_dir / 'colmap'
        self.pipeline_log = self.worker_dir / 'pipeline.log'
        self.sparse_log = self.worker_dir / 'sparse.log'
        self.register_log = self.worker_dir / 'register.log'
        self.dense_pcd_log = self.worker_dir / 'dense_pcd.log'

        self.sparse_dir = self.colmap_dir / 'sparse'  # generated by colmap
        self.register_dir = self.colmap_dir / 'registered'
        self.dense_pcd_dir = self.colmap_dir / 'dense'
        self.start_end_frames = start_end_frames
        self.remove_list = remove_list


        if not make_log_and_dirs:
            return
        os.makedirs(self.worker_dir, exist_ok=True)
        self.logger = setup_logger('demo-logger', self.pipeline_log)
        self.logger.info("Run start")
        assert os.path.exists(self.pipeline_log)

    def extract_frames(self, with_skip=True):
        # num_expected_frames = -1
     #   import pdb; pdb.set_trace()
        if with_skip and os.path.exists(self.frames_dir) and len(os.listdir(self.frames_dir)) > 0:
            print(f'{self.frames_dir} exist and is non-empty, skip')
            return

        cmd1 = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', self.video_file
        ]
        # extract output resolution
        p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = p.communicate()
        print('Original resolution: ', out)
        w, h = out.decode('utf-8').strip().split('x')
        h, w = int(h), int(w)
        if w >= h:
            h = h * self.longside // w
            w = self.longside
        else:
            w = w * self.longside // h
            h = self.longside

        s = f'{w}x{h}'
        os.makedirs(self.frames_dir, exist_ok=True)

        print("Extracting frames... ")
        cmd2 = [
        "ffmpeg",
        "-i", self.video_file,
        "-q:v", "1",
        "-vf", "fps=30",
        "-s", s,
        "-start_number", "0",              # <-- output option goes here
        f"{self.frames_dir}/%06d.png",
    ]
        cmd2 = ' '.join(cmd2)
        p = subprocess.call(cmd2, shell=True)
        self.logger.info(f'Extract frames done')

    def run_homography(self):
        self.logger.info(f'Run homography')
        script = 'homography_filter/run_homo_sateesh.py'
        cmd = ['python', script, '--src',
               str(self.frames_dir), '--dst_file', str(self.homo_path), '--overlap', f'{self.homo_overlap}']
        if self.parallel:
            cmd += ['--workers', '16']
        if self.start_end_frames is not None:
            cmd += ['--global_json', str(self.start_end_frames)]
        cmd += ['--drop_man_frames']
        print(' '.join(cmd))
        if os.path.exists(self.homo_path):
            with open(self.homo_path, 'r') as fp:
                lines = fp.readlines()
            n_lines = len(lines)
            print(f'{self.homo_path} with {n_lines}, skip')
            self.logger.info(f'{self.homo_path} with {n_lines}, skip')
            return
        cmd = ' '.join(cmd)
        self.logger.info(cmd)
        p = subprocess.call(cmd, shell=True)
        self.logger.info(f'Homography Done')

    def run_sparse_reconstruct(self, script_path='demo/reconstruct_sparse.sh'):
        status = self.get_summary()
        if status['num_sparse_models'] > 0:
            self.logger.info(f'Found {status["num_sparse_models"]} sparse models, skip sparse reconstruction()')
            print(f'Found {status["num_sparse_models"]} sparse models, skip sparse reconstruction()')
            return
        self.logger.info(f'Run sparse')
        cmd = [
            'bash', script_path,
            str(self.worker_dir), str(self.camera_model), str(self.frames_dir)
        ]
        print(' '.join(cmd))
        print('Check sparse log at ', self.sparse_log)
        self.logger.info(' '.join(cmd))
        with open(self.sparse_log, 'w') as sparse_fp:
            p = subprocess.run(cmd, stdout=sparse_fp, stderr=sparse_fp)
        # out, err = p.communicate()
        if p.returncode != 0:
            print(f'Error in sparse reconstruction. See {self.sparse_log}')
            sys.exit(1)
        self.logger.info(f'Done sparse')
    
    def add_frames(self, nav_demos=None, skip_demos=None,
                   pre_il_lo_offset=150, pre_il_hi_offset=50, frame_step=2,
                   man_frames_per_demo=4):
        """Re-add per-demo pre-IL frames to homo90.txt after the homography filter.

        Window logic (entry = global_start_end_frames.json[demo]):
          - il_start    = entry[2]
          - end_of_demo = entry[3]
          - nav: keep stride-`frame_step` over [il_start - pre_il_lo_offset, il_start + pre_il_hi_offset]
          - man: keep `man_frames_per_demo` evenly-spaced frames over
                 [max(span_lo, il_start - pre_il_lo_offset), il_start - 1]
                 — clamped to the demo's own span so neighboring demos don't bleed in,
                 and capped at a fixed small count (default 4) since each
                 manipulation only contributes pre-IL context, not parallax.
          - skip_demos: drop the demo's full frame span from homo90.txt entirely.

        Globally forbidden (re-added frames must not land here):
          - every demo's [il_start, end_of_demo] (matches homography filter's
            --drop_man_frames behavior; nav demos' forbidden range is tiny)
          - every skip_demos demo's full span
        """

        def _evenly_spaced(lo, hi, n):
            if lo > hi or n <= 0:
                return []
            if n == 1:
                return [(lo + hi) // 2]
            return sorted({int(round(lo + i * (hi - lo) / (n - 1))) for i in range(n)})

        if nav_demos is None:
            nav_demos = []
        if isinstance(nav_demos, str):
            nav_demos = [nav_demos]
        if skip_demos is None:
            skip_demos = []
        if isinstance(skip_demos, str):
            skip_demos = [skip_demos]
        nav_set  = set(nav_demos)
        skip_set = set(skip_demos)

        if self.start_end_frames is None:
            return
        with open(self.start_end_frames, "r") as f:
            start_end_frames = json.load(f)

        # Per-demo span = (prev_demo_end + 1, this_demo_end_of_demo). Used to
        # remove every frame of a skip_demo from homo90.txt.
        sorted_keys = sorted(start_end_frames.keys(),
                             key=lambda k: start_end_frames[k][3])
        span_lo = {}
        prev_end = -1
        for k in sorted_keys:
            span_lo[k] = prev_end + 1
            prev_end  = start_end_frames[k][3]

        frames_to_keep = set()
        frames_to_drop = set()
        global_forbidden = set()

        # Pass 1: build the global forbidden set (per-demo IL windows + skip_demo full spans).
        for key, entry in start_end_frames.items():
            il_start    = entry[2]
            end_of_demo = entry[3]
            for n in range(il_start, end_of_demo + 1):
                global_forbidden.add(f'{n:06d}.png')
            if key in skip_set:
                lo, hi = span_lo[key], end_of_demo
                for n in range(lo, hi + 1):
                    fname = f'{n:06d}.png'
                    global_forbidden.add(fname)
                    frames_to_drop.add(fname)

        # Pass 2: per-demo keep windows (filtered by global_forbidden so a nav
        # demo's +50 buffer can't drag a neighboring demo's IL frames back in).
        for key, entry in start_end_frames.items():
            if key in skip_set:
                print(f"[add_frames] skip_demos: dropping {key} entirely "
                      f"({span_lo[key]}..{entry[3]})")
                continue

            il_start = entry[2]
            if key in nav_set:
                keep_lo = max(0, il_start - pre_il_lo_offset)
                keep_hi = il_start + pre_il_hi_offset
                rng = list(range(keep_lo, keep_hi + 1, frame_step))
                tag = "nav"
                window_str = f"[{keep_lo}, {keep_hi}] step={frame_step}"
            else:
                # man: pick man_frames_per_demo evenly-spaced frames within
                # the demo's own pre-IL chunk. Clamping to span_lo prevents
                # picks from leaking into the previous demo's manipulation
                # window or its own pre-IL contribution.
                keep_lo = max(span_lo[key], il_start - pre_il_lo_offset)
                keep_hi = il_start - 1
                rng = _evenly_spaced(keep_lo, keep_hi, man_frames_per_demo)
                tag = "man"
                window_str = (f"[{keep_lo}, {keep_hi}] "
                              f"n={man_frames_per_demo}")
            kept_for_demo = 0
            for n in rng:
                fname = f'{n:06d}.png'
                if fname in global_forbidden:
                    continue
                frames_to_keep.add(fname)
                kept_for_demo += 1
            # man-only: also include the LAST manipulation frame (colmap_end =
            # entry[1]) of each man demo, bypassing global_forbidden so it
            # survives the il-window exclusion. Useful for downstream tools
            # that need a pose at the end of each manipulation.
            if key not in nav_set:
                colmap_end = entry[1]
                last_man = f'{colmap_end:06d}.png'
                if last_man not in frames_to_keep:
                    frames_to_keep.add(last_man)
                    print(f"[add_frames] man-last: {key} added frame {last_man}")
            print(f"[add_frames] {tag}: {key} window={window_str} kept={kept_for_demo}")

        with open(self.homo_path, 'r') as fp:
            lines = [l.strip() for l in fp.readlines() if l.strip()]

        before = len(lines)
        lines = [l for l in lines if l not in frames_to_drop]
        dropped = before - len(lines)

        existing = set(lines)
        added = [f for f in frames_to_keep if f not in existing]
        lines.extend(added)

        with open(self.homo_path, 'w') as fp:
            for l in sorted(set(lines)):
                fp.write(l + '\n')

        final_n = len(set(lines))
        print(f"[add_frames] homo90.txt: {before} → {final_n} "
              f"(dropped {dropped}, added {len(added)})")
        if self.max_homo_frames and final_n > self.max_homo_frames:
            print(
                f"[add_frames] WARNING: homo90.txt has {final_n} frames "
                f"> max_homo_frames={self.max_homo_frames}. COLMAP will run "
                f"but will be slow. Tighten one of "
                f"{{pre_il_lo_offset, man_frames_per_demo, nav_demos_for_colmap, "
                f"frame_step}} to reduce, or raise max_homo_frames."
            )


    def run_register(self, script_path='demo/register_dense.sh'):
        summary = self.get_summary()
        max_sparse_ind = summary['max_sparse_ind']
        if summary['num_register'] > 0:
            print(f'Found {summary["num_register"]} already registered, skiping')
            return
        self.logger.info(f'Run Register')
        cmd = [
            'bash', script_path,
            str(self.worker_dir), str(self.camera_model), str(max_sparse_ind)
        ]
        print(' '.join(cmd))
        self.logger.info(' '.join(cmd))
        with open(self.register_log, 'w') as register_fp:
            p = subprocess.run(cmd, stdout=register_fp, stderr=register_fp)
        self.logger.info(f'Done Register')

    def run_dense_pcd(self, script_path='demo/dense_point_cloud.sh'):
        summary = self.get_summary()
        max_sparse_ind = summary['max_sparse_ind']
        if os.path.exists(self.dense_pcd_dir / 'fused.ply'):
            print(f'fused.ply already exist in {self.dense_pcd_dir}, skiping')
            return
        self.logger.info(f'Run Dense PCD (patch stereo)')
        cmd = [
            'bash', script_path,
            str(self.worker_dir), str(max_sparse_ind)
        ]
        print(' '.join(cmd))
        self.logger.info(' '.join(cmd))
        with open(self.dense_pcd_log, 'w') as dense_pcd_fp:
            p = subprocess.run(cmd, stdout=dense_pcd_fp, stderr=dense_pcd_fp)
        self.logger.info(f'Done Dense PCD')

    def execute(self):
        self.extract_frames()
        self.run_homography()
        if not osp.exists(self.homo_path):
            print(f'{self.homo_path} not exist after homography, abort')
            return
        if self.nav_demo is not None or self.skip_demos is not None:
            self.add_frames(
                nav_demos=self.nav_demo,
                skip_demos=self.skip_demos,
                pre_il_lo_offset=self.pre_il_lo_offset,
                pre_il_hi_offset=self.pre_il_hi_offset,
                frame_step=self.frame_step,
                man_frames_per_demo=self.man_frames_per_demo,
            )
       # import pdb; pdb.set_trace()
      #  self.add_frames("demo_2")
      #  self.add_frames("demo_3")
        if self.remove_list is not None and osp.exists(self.remove_list):
            with open(self.remove_list, 'r') as f:
                to_remove = set(line.strip() for line in f if line.strip())
            with open(self.homo_path, 'r') as f:
                lines = f.readlines()
            lines = [l for l in lines if l.strip() not in to_remove]
            with open(self.homo_path, 'w') as f:
                f.writelines(lines)
            print(f"Removed {len(to_remove)} frames from homo90.txt via remove_list")
        if self.opt_cam:
            self.run_sparse_reconstruct(script_path='demo/reconstruct_sparse_no_prior.sh')
        else:
            self.run_sparse_reconstruct()
        if not self.get_summary()['num_sparse_models'] > 0:
            print(f"num_sparse_models <= 0 after sparse reconstruction, abort")
            return
       # self.run_register()
       # self.run_dense_pcd()
    
    def get_summary(self) -> dict:
        """
        N-frames, N-homo, N-sparse-models, max_sparse_ind, N-sparse-images, N-register
        """
        info = dict(
            video=self.video_file,
            num_frames=-1, num_homo=-1, num_sparse_models=-1,
            max_sparse_ind=-1, num_sparse_images=-1, num_register=-1
        )
        info['num_frames'] = len(os.listdir(self.frames_dir))
        if not os.path.exists(self.homo_path):
            return info

        with open(self.homo_path) as fp:
            info['num_homo'] = len(fp.readlines())
    
        if not osp.exists(self.sparse_dir):
            return info

        info['num_sparse_models'] = len(os.listdir(self.sparse_dir))
        for mod in os.listdir(self.sparse_dir):
            mod_path = osp.join(self.sparse_dir, mod)
            recon = pycolmap.Reconstruction(mod_path)
            num_images = recon.num_images()
            if num_images > info['num_sparse_images']:
                info['num_sparse_images'] = num_images
                info['max_sparse_ind'] = mod  # str

        reg_path = osp.join(self.register_dir)
        if not osp.exists(osp.join(reg_path, 'images.bin')):
            return info
        recon = pycolmap.Reconstruction(reg_path)
        num_images = recon.num_images()
        info['num_register'] = num_images
        
        return info

if __name__ == '__main__':
    args = parse_args()
    if args.out_dir == 'outputs/demo':
        print("Default out dir, exiting")
        sys.exit(0)
    executor = PipelineExecutor(
        args.video_path, out_dir=args.out_dir, start_end_frames=args.start_end_frames, nav_demo=args.nav_demo, opt_cam=args.opt_cam,
        longside=args.longside, homo_overlap=args.homo_overlap, shared_frames_dir=args.shared_frames_dir,
        parallel=args.parallel, remove_list=args.remove_list, skip_demos=args.skip_demos,
        pre_il_lo_offset=args.pre_il_lo_offset, pre_il_hi_offset=args.pre_il_hi_offset,
        frame_step=args.frame_step,
        man_frames_per_demo=args.man_frames_per_demo,
        max_homo_frames=args.max_homo_frames)
    executor.execute()
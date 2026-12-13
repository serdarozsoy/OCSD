import argparse
from multiprocessing import Pool
from os.path import basename, join, splitext

import numpy as np
from tqdm import tqdm
from hik.data.kitchen import Kitchen

from social_diffusion import REPO_ROOT, get_hik_dir, get_output_dir, set_hik_dir
from social_diffusion.datasets.kitchen import KITCHEN_SKELETON
from social_diffusion.vis.plot import plot_seq

EVAL_DATASET = "D"
_KITCHEN = None  # loaded once per worker process


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize OCSD forecasts on HiK.")
    parser.add_argument("--pred", type=str, default=str(REPO_ROOT / "predictions" / "ocsd_hik_2s.pkl"))
    parser.add_argument("--hik_dir", type=str, default=None,
                        help="HiK dataset root (default: $HIK_DATA_DIR or data/hik).")
    parser.add_argument("--n_in", type=int, default=24,
                        help="Observed frames; predictions are colored from this frame on.")
    parser.add_argument("--action", type=str, default="sitting_down",
                        choices=["walking", "sitting_down", "whiteboard", "sink", "cupboard", "coffee"])
    parser.add_argument("--scenarios", type=int, nargs="+", default=None,
                        help="Indices of the test entries to render (default: first 6).")
    parser.add_argument("--samples", type=int, nargs="+", default=None,
                        help="Indices of the generated samples to render (default: all).")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def _init_worker(hik_dir):
    global _KITCHEN
    _KITCHEN = Kitchen.load_for_dataset(dataset=EVAL_DATASET, data_location=join(hik_dir, "scenes"))


def render_seq(job):
    plot_seq(
        seq=job["Seq_pred"],
        seq_gt=job["Seq_gt"],
        kitchen=_KITCHEN,
        path=job["vis_path"],
        skel=KITCHEN_SKELETON,
        is_group=True,
        predict_from_frame=job["n_in"],
        mark_origin=True,
        target_id=job["target_id"],
    )


def main():
    args = parse_args()
    set_hik_dir(args.hik_dir)

    eval_data = np.load(args.pred, allow_pickle=True)
    entries = eval_data[args.action]
    scenarios = args.scenarios if args.scenarios is not None else list(range(min(6, len(entries))))

    n_samples, n_frames, n_person, jd = entries[0]["Poses3d_out_pred"].shape
    print(f"{len(entries)} entries for '{args.action}', {n_samples} samples each, {n_frames} frames.")
    samples = args.samples if args.samples is not None else list(range(n_samples))

    pred_name = splitext(basename(args.pred))[0]
    out_dir = args.out_dir or join(get_output_dir(), "vis", f"{pred_name}_{args.action}")

    jobs = []
    for i in scenarios:
        entry = entries[i]
        seq_gt = np.concatenate([entry["Poses3d_in"], entry["Poses3d_out"]], axis=0)
        target_id = entry["pids"].index(entry["target_pid"])
        for j in samples:
            jobs.append({
                "Seq_pred": entry["Poses3d_out_pred"][j],
                "Seq_gt": seq_gt,
                "vis_path": join(out_dir, f"scenario_{i}_sample_{j}"),
                "target_id": target_id,
                "n_in": args.n_in,
            })

    print(f"Rendering {len(jobs)} videos to {out_dir}")
    with Pool(args.workers, initializer=_init_worker, initargs=(get_hik_dir(),)) as p:
        list(tqdm(p.imap(render_seq, jobs), total=len(jobs)))


if __name__ == "__main__":
    main()

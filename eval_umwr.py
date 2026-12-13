import argparse
import pickle
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from ndms.database import Database
from social_diffusion import REPO_ROOT

ACTIONS = ["walking", "sitting_down", "whiteboard", "sink", "cupboard", "coffee"]
N_JOINTS = 29


def parse_args():
    parser = argparse.ArgumentParser(description="UMWR on HiK forecasts.")
    parser.add_argument("--pred", type=str, default=str(REPO_ROOT / "predictions" / "ocsd_hik_2s.pkl"))
    parser.add_argument("--n_in", type=int, default=24, help="Observed frames used during prediction.")
    parser.add_argument("--seconds", type=int, nargs="+", default=[2, 4, 6, 8, 10])
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--kappa", type=int, default=8, help="Motion word length.")
    parser.add_argument("--window_mode", type=str, default="nth_second", choices=["nth_second", "cumulative"])
    parser.add_argument("--out", type=str, default=None, help="Optional .pkl file for the raw per-window values.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def umwr_for_subsequence(subseq: np.ndarray, db: Database) -> float:
    """subseq: (T_sub, 87). Unique NN motion words / number of motion words."""
    _, identities = db.rolling_query(subseq)
    if len(identities) == 0:
        return 0.0
    identities = np.array(identities)
    return float(len(np.unique(identities)) / identities.size)


def window(sec: int, fps: int, window_mode: str):
    if window_mode == "cumulative":
        return 0, fps * sec
    return fps * (sec - 1), fps * sec  # n-th second block


def compute_umwr(results: dict, actions: List[str], n_in: int, kappa: int = 8, fps: int = 25,
                 seconds_list: List[int] = (2, 4, 6, 8, 10), window_mode: str = "nth_second",
                 verbose: bool = False) -> Dict[str, Dict]:
    out = {}
    kminus1 = kappa - 1
    for act in actions:
        samples = results[act]
        gt_sequences = [np.concatenate([s["Poses3d_in"], s["Poses3d_out"]], axis=0) for s in samples]
        db = Database(gt_sequences, motion_word_size=kappa, ss=1)

        umwr_model = {sec: [] for sec in seconds_list}
        umwr_gt = {sec: [] for sec in seconds_list}
        n_skipped_gt = 0
        for sample in tqdm(samples, desc=f"[UMWR] {act}", disable=not verbose):
            poses3d_in = sample["Poses3d_in"]  # (n_in, P, 87)
            gt_out = sample["Poses3d_out"]     # (n_out, P, 87)

            # ground truth reference
            for pid in range(gt_out.shape[1]):
                in_tail = poses3d_in[-kminus1:, pid].reshape(-1, N_JOINTS, 3)
                chi = np.concatenate([in_tail, gt_out[:, pid].reshape(-1, N_JOINTS, 3)], axis=0)
                chi_flat = chi.reshape(chi.shape[0], -1)
                for sec in seconds_list:
                    start, end = window(sec, fps, window_mode)
                    if end <= chi_flat.shape[0] and end - start > db.motion_word_size:
                        try:
                            umwr_gt[sec].append(umwr_for_subsequence(chi_flat[start:end], db))
                        except Exception:
                            n_skipped_gt += 1  # degenerate GT poses (e.g. invalid hips)

            # predictions
            preds = sample["Poses3d_out_pred"]  # (n_samples, n_in + n_out, P, 87)
            n_samples, _, n_person, _ = preds.shape
            for sample_id in range(n_samples):
                for pid in range(n_person):
                    seq_person = preds[sample_id, n_in:, pid]
                    if np.all(seq_person == 0):
                        continue
                    if pid < poses3d_in.shape[1]:
                        in_tail = poses3d_in[-kminus1:, pid].reshape(-1, N_JOINTS, 3)
                    else:
                        in_tail = np.zeros((0, N_JOINTS, 3), dtype=np.float32)
                    chi = np.concatenate([in_tail, seq_person.reshape(-1, N_JOINTS, 3)], axis=0)
                    chi_flat = chi.reshape(chi.shape[0], -1)
                    for sec in seconds_list:
                        start, end = window(sec, fps, window_mode)
                        if end <= chi_flat.shape[0] and end - start > db.motion_word_size:
                            umwr_model[sec].append(umwr_for_subsequence(chi_flat[start:end], db))

        if verbose:
            for sec in seconds_list:
                m, g = np.array(umwr_model[sec]), np.array(umwr_gt[sec])
                print(f"[UMWR] {act:<12} sec={sec:>2} windows={m.size:>6} "
                      f"model={m.mean() if m.size else np.nan:.4f} gt={g.mean() if g.size else np.nan:.4f}")
            if n_skipped_gt:
                print(f"[UMWR] {act}: skipped {n_skipped_gt} degenerate GT windows")
        out[act] = {"umwr_per_second": umwr_model, "gt_umwr_by_second": umwr_gt}
    return out


def main():
    args = parse_args()
    with open(args.pred, "rb") as f:
        results = pickle.load(f)
    actions = [a for a in ACTIONS if a in results]

    # only keep horizons that fit into the stored forecast
    n_out = results[actions[0]][0]["Poses3d_out"].shape[0]
    max_len = args.kappa - 1 + n_out
    seconds = [s for s in args.seconds if window(s, args.fps, args.window_mode)[1] <= max_len]
    dropped = sorted(set(args.seconds) - set(seconds))
    if dropped:
        print(f"Skipping horizons {dropped}s: forecast has only {n_out} frames.")

    res = compute_umwr(results, actions, n_in=args.n_in, kappa=args.kappa, fps=args.fps,
                       seconds_list=seconds, window_mode=args.window_mode, verbose=args.verbose)

    def avg(key, sec):
        return np.mean([np.mean(res[a][key][sec]) for a in actions])

    print("UMWR (average over actions)")
    print(f"{'':<8}" + " ".join(f"{str(s) + 's':>7}" for s in seconds))
    print(f"{'model':<8}" + " ".join(f"{avg('umwr_per_second', s):7.4f}" for s in seconds))
    print(f"{'GT':<8}" + " ".join(f"{avg('gt_umwr_by_second', s):7.4f}" for s in seconds))

    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(res, f)
        print(f"Saved raw values to {args.out}")


if __name__ == "__main__":
    main()

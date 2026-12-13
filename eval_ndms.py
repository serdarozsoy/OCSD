import argparse
import pickle

import numpy as np

from ndms.database import Database
from social_diffusion import REPO_ROOT

ACTIONS = ["walking", "sitting_down", "whiteboard", "sink", "cupboard", "coffee"]


def parse_args():
    parser = argparse.ArgumentParser(description="NDMS on HiK forecasts.")
    parser.add_argument("--pred", type=str, default=str(REPO_ROOT / "predictions" / "ocsd_hik_2s.pkl"))
    parser.add_argument("--n_in", type=int, default=24, help="Observed frames used during prediction.")
    parser.add_argument("--n_out", type=int, default=56, help="Forecast frames stored in the pickle.")
    parser.add_argument("--motion_word_size", type=int, default=8)
    parser.add_argument("--out", type=str, default=None, help="Optional .txt file for the scores.")
    return parser.parse_args()


def compute_ndms(results, n_in, n_out, motion_word_size=8):
    scores_per_action = {}
    for act in ACTIONS:
        if act not in results:
            continue
        print(f"Evaluating action: {act}")
        samples = results[act]

        # database of real motion: full GT sequences (observed + future) of this action
        gt_sequences = []
        for sample in samples:
            assert sample["Poses3d_in"].shape[0] == n_in, (
                f"Expected Poses3d_in length {n_in}, got {sample['Poses3d_in'].shape[0]}")
            assert sample["Poses3d_out"].shape[0] == n_out, (
                f"Expected Poses3d_out length {n_out}, got {sample['Poses3d_out'].shape[0]}")
            gt_sequences.append(np.concatenate([sample["Poses3d_in"], sample["Poses3d_out"]], axis=0))
        db = Database(gt_sequences, motion_word_size=motion_word_size)

        act_scores = []
        for sample in samples:
            seq = sample["Poses3d_out_pred"]  # (n_samples, n_in + n_out, P, 87)
            n_samples, _, n_person, _ = seq.shape
            for sample_id in range(n_samples):
                for pid in range(n_person):
                    seq_person = seq[sample_id, n_in:, pid]
                    if np.all(seq_person == 0):
                        continue
                    scores, _ = db.rolling_query(seq_person)
                    act_scores.append(scores)

        scores_per_action[act] = np.mean(np.concatenate(act_scores))
    return scores_per_action


def main():
    args = parse_args()
    with open(args.pred, "rb") as f:
        results = pickle.load(f)

    scores = compute_ndms(results, args.n_in, args.n_out, args.motion_word_size)
    avg = np.mean(list(scores.values()))

    lines = [f"{act:<14} NDMS: {s:.4f}" for act, s in scores.items()]
    lines.append(f"{'average':<14} NDMS: {avg:.4f}")
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

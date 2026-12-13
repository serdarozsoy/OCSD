import argparse
import pickle

import numpy as np

from social_diffusion import REPO_ROOT

ACTIONS = ["walking", "sitting_down", "whiteboard", "sink", "cupboard", "coffee"]
DIMS = 3
ROOT_JOINT_IDX = 0

# Defaults per dataset; any flag given explicitly overrides them.
DATASETS = {
    "hik": dict(pred=str(REPO_ROOT / "predictions" / "ocsd_hik_2s.pkl"), n_joints=29, n_in=24,
                frames=[13, 25, 38, 50], max_frame=50),
    "hoim3": dict(pred=str(REPO_ROOT / "predictions" / "ocsd_hoim3_2s.pkl"), n_joints=24, n_in=32,
                  frames=[15, 30, 45, 60], max_frame=60),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Path / pose error on HiK or HOI-M3.")
    parser.add_argument("--dataset", type=str, default="hik", choices=sorted(DATASETS),
                        help="Also sets the defaults of the options marked [dataset].")
    parser.add_argument("--pred", type=str, default=None,
                        help="[dataset] Prediction pickle (default: predictions/ocsd_<dataset>_2s.pkl).")
    parser.add_argument("--n_in", type=int, default=None,
                        help="[dataset] Observed frames used during prediction (24 for HiK, 32 for HOI-M3).")
    parser.add_argument("--frames", type=int, nargs="+", default=None,
                        help="[dataset] Future frames (1-based) reported individually.")
    parser.add_argument("--labels", type=str, nargs="+", default=["0.5s", "1.0s", "1.5s", "2.0s"])
    parser.add_argument("--max_frame", type=int, default=None,
                        help="[dataset] 'mean' column averages over future frames 1..max_frame.")
    parser.add_argument("--verbose", action="store_true",
                        help="Also print results per action (HiK) or per sequence (HOI-M3).")
    args = parser.parse_args()
    for key, value in DATASETS[args.dataset].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def frame_errors(gt_frame, pred_frame):
    """Path error (root L2) and pose error (root-aligned MPJPE over non-root joints)."""
    gt_root = gt_frame[ROOT_JOINT_IDX]
    pred_root = pred_frame[ROOT_JOINT_IDX]
    path_err = np.linalg.norm(gt_root - pred_root)

    gt_non_root = np.delete(gt_frame - gt_root, ROOT_JOINT_IDX, axis=0)
    pred_non_root = np.delete(pred_frame - pred_root, ROOT_JOINT_IDX, axis=0)
    pose_err = np.mean(np.linalg.norm(gt_non_root - pred_non_root, axis=-1))
    return path_err, pose_err


def target_sequences(sample, n_in, n_joints):
    """HiK: GT (T_out, J, 3) and predictions (n_samples, T_out, J, 3) of the target person."""
    idx = sample["pids"].index(sample["target_pid"])
    gt_seq = sample["Poses3d_out"][:, idx].reshape(-1, n_joints, DIMS)
    pred = sample["Poses3d_out_pred"][:, n_in:, idx]
    n_samples, n_out, _ = pred.shape
    yield gt_seq, pred.reshape(n_samples, n_out, n_joints, DIMS)


def all_person_sequences(sample, n_in, n_joints):
    """HOI-M3: GT (T_out, J, 3) and predictions (n_samples, T_out, J, 3) of every person in the window."""
    gt = sample["Poses3d_out"]
    pred = sample["Poses3d_out_pred"][:, n_in:]
    n_samples, n_out, n_person, _ = pred.shape
    for idx in range(n_person):
        gt_seq = gt[:, idx].reshape(-1, n_joints, DIMS)
        if np.all(gt_seq == 0):  # person absent in this window
            continue
        yield gt_seq, pred[:, :, idx].reshape(n_samples, n_out, n_joints, DIMS)


def mean_of_samples(gt_seq, pred_seqs, eval_frame, skip_empty_gt=False):
    """Average path/pose error over all (non-empty) samples at a 1-based future frame."""
    if skip_empty_gt and np.all(gt_seq[eval_frame - 1] == 0):  # person absent at this frame
        return None
    paths, poses = [], []
    for pred_seq in pred_seqs:
        if np.all(pred_seq == 0):
            continue
        p, q = frame_errors(gt_seq[eval_frame - 1], pred_seq[eval_frame - 1])
        paths.append(p)
        poses.append(q)
    if not paths:
        return None
    return np.mean(paths), np.mean(poses)


def evaluate(results, dataset, n_in, n_joints, frames, max_frame):
    """
    :return: errors per group (HiK: action, HOI-M3: sequence) and their average over groups
    """
    if dataset == "hik":
        groups = [act for act in ACTIONS if act in results]
        sequences_fn, skip_empty_gt = target_sequences, False
    else:
        groups = list(results.keys())
        sequences_fn, skip_empty_gt = all_person_sequences, True

    per_group = {}
    for group in groups:
        at_frame = {f: ([], []) for f in frames}
        all_frames = ([], [])
        for sample in results[group]:
            for gt_seq, pred_seqs in sequences_fn(sample, n_in, n_joints):
                last = min(max_frame, gt_seq.shape[0], pred_seqs.shape[1])
                for f in frames:
                    if f > gt_seq.shape[0]:
                        continue
                    r = mean_of_samples(gt_seq, pred_seqs, f, skip_empty_gt)
                    if r is not None:
                        at_frame[f][0].append(r[0])
                        at_frame[f][1].append(r[1])
                for f in range(1, last + 1):
                    r = mean_of_samples(gt_seq, pred_seqs, f, skip_empty_gt)
                    if r is not None:
                        all_frames[0].append(r[0])
                        all_frames[1].append(r[1])
        per_group[group] = {
            "path": [np.mean(at_frame[f][0]) if at_frame[f][0] else 0 for f in frames]
            + [np.mean(all_frames[0]) if all_frames[0] else 0],
            "pose": [np.mean(at_frame[f][1]) if at_frame[f][1] else 0 for f in frames]
            + [np.mean(all_frames[1]) if all_frames[1] else 0],
        }
    avg = {k: np.mean([per_group[g][k] for g in per_group], axis=0) for k in ("path", "pose")}
    return per_group, avg


def fmt_row(name, path, pose, width):
    vals = " ".join(f"{v * 1000:7.1f}" for v in path) + " |" + " ".join(f"{v * 1000:7.1f}" for v in pose)
    return f"{name:<{width}}{vals}"


def main():
    args = parse_args()
    assert len(args.labels) == len(args.frames), "--labels must match --frames"
    with open(args.pred, "rb") as f:
        results = pickle.load(f)

    per_group, avg = evaluate(results, args.dataset, args.n_in, args.n_joints, args.frames, args.max_frame)

    cols = args.labels + ["mean"]
    header = " ".join(f"{c:>7}" for c in cols)
    width = max([14] + [len(g) + 1 for g in per_group]) if args.verbose else 14
    print(f"{'':<{width}}{'Path Error (mm)':^{8 * len(cols)}}|{'Pose Error (mm)':^{8 * len(cols)}}")
    print(f"{'':<{width}}{header} |{header}")
    if args.verbose:
        for group, r in per_group.items():
            print(fmt_row(group, r["path"], r["pose"], width))
    print(fmt_row("average", avg["path"], avg["pose"], width))


if __name__ == "__main__":
    main()

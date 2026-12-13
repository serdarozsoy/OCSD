import argparse
import os
import pickle
from os.path import join

import numpy as np
import torch
from tqdm import tqdm
from hik.eval import Evaluator

from social_diffusion import REPO_ROOT, get_hik_dir, get_static_objects_path, set_hik_dir
from social_diffusion.datasets.kitchen import get_kitchen_local_dataset
from social_diffusion.forecast import forecast
from social_diffusion.train import load_socdiff

EVAL_DATASET = "D"  # HiK test kitchen
N_JOINTS = 29

# Defaults per released model; any flag given explicitly overrides them.
PRESETS = {
    "hik_2s": dict(ckpt_dir=str(REPO_ROOT / "checkpoints" / "ocsd_hik_2s"), epoch=90, n_in=24, n_out=56,
                   out=str(REPO_ROOT / "predictions" / "ocsd_hik_2s.pkl")),
    "hik_10s": dict(ckpt_dir=str(REPO_ROOT / "checkpoints" / "ocsd_hik_10s"), epoch=120, n_in=48, n_out=256,
                    out=str(REPO_ROOT / "predictions" / "ocsd_hik_10s.pkl")),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate OCSD forecasts on the HiK test set.")
    parser.add_argument("--hik_dir", type=str, default=None,
                        help="HiK dataset root (default: $HIK_DATA_DIR or data/hik).")
    parser.add_argument("--setting", type=str, default="hik_2s", choices=sorted(PRESETS),
                        help="Model variant; also sets the defaults of the four options below.")
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="Folder that contains ema_<epoch-1>.pt (default: checkpoints/ocsd_<setting>).")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Loads ema_<epoch-1>.pt (default: 90 for hik_2s, 120 for hik_10s).")
    parser.add_argument("--n_in", type=int, default=None,
                        help="Observed frames at 25 fps (default: 24 for hik_2s, 48 for hik_10s).")
    parser.add_argument("--n_out", type=int, default=None,
                        help="Forecast frames loaded from the test set (default: 56 for hik_2s, 256 for hik_10s).")
    parser.add_argument("--n_frames", type=int, default=None,
                        help="Model sequence length (default: n_in + n_out).")
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--n_samples", type=int, default=4, help="Stochastic samples per test entry.")
    parser.add_argument("--out", type=str, default=None,
                        help="Output pickle (default: predictions/ocsd_<setting>.pkl).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N entries per action (quick test).")
    parser.add_argument("--actions", type=str, nargs="+", default=None,
                        help="Only process these actions (default: all), e.g. to split a run over GPUs.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    for key, value in PRESETS[args.setting].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def load_trained_model(ckpt_dir, n_in, n_frames, hidden_dim, epoch, device, setting="hik_2s"):
    ds_train, _, skel = get_kitchen_local_dataset(n_frames=n_frames, n_in=n_in)
    _, ema_diffusion = load_socdiff(
        model_dir=ckpt_dir,
        n_in=n_in,
        n_frames=n_frames,
        hidden_dim=hidden_dim,
        epoch=epoch,
        skel=skel,
        device=device,
        setting=setting,
    )
    return ds_train, ema_diffusion


def main():
    args = parse_args()
    set_hik_dir(args.hik_dir)
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    n_in, n_out = args.n_in, args.n_out
    n_frames = args.n_frames if args.n_frames is not None else n_in + n_out
    device = torch.device(args.device)

    hik_dir = get_hik_dir()
    ev = Evaluator(join(hik_dir, "hik_test.json"), dataset=EVAL_DATASET, data_path=hik_dir)
    kitchen_objects_np = np.load(get_static_objects_path(EVAL_DATASET))

    ds_train, ema_diffusion = load_trained_model(
        args.ckpt_dir, n_in, n_frames, args.hidden_dim, args.epoch, device, setting=args.setting
    )

    data = ev.data[ev.dataset]
    results = {}
    if args.actions is not None:
        unknown = sorted(set(args.actions) - set(data.keys()))
        if unknown:
            raise ValueError(f"Unknown actions {unknown}; available: {sorted(data.keys())}")
    for action in data.keys():
        if args.actions is not None and action not in args.actions:
            continue
        entries = data[action]
        if args.limit is not None:
            entries = entries[: args.limit]
        print(f"Action '{action}': {len(entries)} entries")
        results[action] = []
        for entry in tqdm(entries, position=0, leave=True):
            target_pid = entry["pid"]
            frame = entry["frame"]

            # all people visible at the query frame
            selected_seqs = []
            has_target = False
            for seq in ev.person_seqs:
                if seq.is_valid_at_frame(frame):
                    if seq.pid == target_pid:
                        has_target = True
                    selected_seqs.append(seq)
            if not has_target:
                raise ValueError(f"Cannot find target pid {target_pid} at frame {frame}")

            n_person = len(selected_seqs)
            n_frames_total = n_in + n_out
            Pids = []
            Mask = np.zeros((n_frames_total, n_person), dtype=np.float32)
            Poses3d = np.zeros((n_frames_total, n_person, N_JOINTS, 3), dtype=np.float32)
            for i, seq in enumerate(selected_seqs):
                poses3d, mask = seq.get_range3d(start_frame=frame - n_in, end_frame=frame + n_out)
                Pids.append(seq.pid)
                Mask[:, i] = mask
                Poses3d[:, i] = poses3d
                if mask[n_in] < 0.5:
                    raise ValueError(f"Cannot find pid{seq.pid} at frame {frame}")

            Poses3d = Poses3d.reshape(Poses3d.shape[0], Poses3d.shape[1], -1)  # (t, p, 87)
            Poses3d_in = np.ascontiguousarray(Poses3d[:n_in])
            Masks_in = np.ascontiguousarray(Mask[:n_in])
            Poses3d_out = np.ascontiguousarray(Poses3d[n_in:])
            Masks_out = np.ascontiguousarray(Mask[n_in:])

            Poses3d_out_pred = forecast(
                ema_diffusion=ema_diffusion,
                ds_train=ds_train,
                Seq=Poses3d_in,
                n_in=n_in,
                objects_world=kitchen_objects_np,
                n_samples=args.n_samples,
            )

            results[action].append(
                {
                    "Poses3d_in": Poses3d_in,
                    "Masks_in": Masks_in,
                    "Poses3d_out": Poses3d_out,
                    "Masks_out": Masks_out,
                    "frames_in": list(range(frame - n_in, frame)),
                    "Poses3d_out_pred": Poses3d_out_pred,
                    "target_pid": target_pid,
                    "pids": Pids,
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()

import argparse
import os
import pickle

import numpy as np
import torch
from tqdm import tqdm

from social_diffusion import REPO_ROOT, set_hoim3_dir
from social_diffusion.datasets.hoim3 import (
    LIVINGROOM_TEST_SCENES,
    Hoim3Scene,
    get_hoim3_local_dataset,
)
from social_diffusion.forecast import forecast
from social_diffusion.train import load_socdiff

SETTING = "hoim3_2s"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate OCSD forecasts on the HOI-M3 test set.")
    parser.add_argument("--hoim3_dir", type=str, default=None,
                        help="Preprocessed HOI-M3 root (default: $HOIM3_DATA_DIR or data/hoim3).")
    parser.add_argument("--ckpt_dir", type=str, default=str(REPO_ROOT / "checkpoints" / "ocsd_hoim3_2s"),
                        help="Folder that contains ema_<epoch-1>.pt.")
    parser.add_argument("--epoch", type=int, default=90, help="Loads ema_<epoch-1>.pt.")
    parser.add_argument("--n_in", type=int, default=32, help="Observed frames at 30 fps.")
    parser.add_argument("--n_out", type=int, default=64, help="Forecast frames at 30 fps.")
    parser.add_argument("--stride", type=int, default=32, help="Frames between two test windows.")
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--n_samples", type=int, default=4, help="Stochastic samples per window.")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "predictions" / "ocsd_hoim3_2s.pkl"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N windows per sequence (quick test).")
    parser.add_argument("--sequences", type=str, nargs="+", default=None,
                        help="Only process these test sequences (default: all), e.g. to split a run over GPUs.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    set_hoim3_dir(args.hoim3_dir)
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    n_in, n_out = args.n_in, args.n_out
    n_total = n_in + n_out
    device = torch.device(args.device)

    names = list(LIVINGROOM_TEST_SCENES)
    if args.sequences is not None:
        unknown = sorted(set(args.sequences) - set(names))
        if unknown:
            raise ValueError(f"Unknown test sequences {unknown}; available: {names}")
        names = [name for name in names if name in args.sequences]

    test_sequences = [scene.to_sequence() for scene in Hoim3Scene.load(names)]
    print(f"Loaded {len(test_sequences)} HOI-M3 test sequences")

    # only used for the pose transforms and the standardization
    ds, _, skel = get_hoim3_local_dataset(n_frames=n_total, n_in=n_in, sequences=test_sequences)
    _, ema_diffusion = load_socdiff(
        model_dir=args.ckpt_dir,
        n_in=n_in,
        n_frames=n_total,
        hidden_dim=args.hidden_dim,
        epoch=args.epoch,
        skel=skel,
        device=device,
        setting=SETTING,
    )

    results = {}
    for seq in test_sequences:
        starts = list(range(0, len(seq) - n_total + 1, args.stride))
        if args.limit is not None:
            starts = starts[: args.limit]
        print(f"Sequence '{seq.name}': {len(starts)} windows")
        results[seq.name] = []
        for t in tqdm(starts, position=0, leave=True):
            Poses3d = seq.Seq[t: t + n_total]  # (n_total, p, 72)
            Poses3d_in = np.ascontiguousarray(Poses3d[:n_in])
            Poses3d_out = np.ascontiguousarray(Poses3d[n_in:])
            Masks_in = (np.abs(Poses3d_in).sum(axis=2) > 0).astype(np.float32)
            Masks_out = (np.abs(Poses3d_out).sum(axis=2) > 0).astype(np.float32)

            Poses3d_out_pred = forecast(
                ema_diffusion=ema_diffusion,
                ds_train=ds,
                Seq=Poses3d_in,
                n_in=n_in,
                objects_world=seq.Object[t + n_in - 1],  # objects at the last observed frame
                n_samples=args.n_samples,
            )

            results[seq.name].append(
                {
                    "Poses3d_in": Poses3d_in,
                    "Masks_in": Masks_in,
                    "Poses3d_out": Poses3d_out,
                    "Masks_out": Masks_out,
                    "frames_in": list(range(t, t + n_in)),
                    "frames_out": list(range(t + n_in, t + n_total)),
                    "Poses3d_out_pred": Poses3d_out_pred,
                    "start_frame": t,
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()

import argparse
from os.path import join

from social_diffusion import get_output_dir, set_hik_dir, set_hoim3_dir
from social_diffusion.train import train_socdiff

PRESETS = {
    "hik_2s": dict(exp_name="ocsd_hik_2s", n_in=24, n_frames=80, epochs=90, batch_size=64, lr=3e-4),
    "hik_10s": dict(exp_name="ocsd_hik_10s", n_in=48, n_frames=304, epochs=120, batch_size=16, lr=1e-4),
    "hoim3_2s": dict(exp_name="ocsd_hoim3_2s", n_in=32, n_frames=96, epochs=90, batch_size=64, lr=3e-4),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train OCSD on HiK or HOI-M3.")
    parser.add_argument("--hik_dir", type=str, default=None,
                        help="HiK dataset root (default: $HIK_DATA_DIR or data/hik).")
    parser.add_argument("--hoim3_dir", type=str, default=None,
                        help="Preprocessed HOI-M3 root (default: $HOIM3_DATA_DIR or data/hoim3).")
    parser.add_argument("--setting", type=str, default="hik_2s", choices=sorted(PRESETS),
                        help="Model variant; also sets the defaults of the options marked [preset].")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="[preset] Checkpoints are saved to output/<exp_name>/.")
    parser.add_argument("--n_in", type=int, default=None, help="[preset] Number of observed frames.")
    parser.add_argument("--n_frames", type=int, default=None,
                        help="[preset] Total number of frames (observed + forecast) seen in training.")
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=None, help="[preset]")
    parser.add_argument("--batch_size", type=int, default=None, help="[preset]")
    parser.add_argument("--lr", type=float, default=None, help="[preset] Adam learning rate.")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    for key, value in PRESETS[args.setting].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main():
    args = parse_args()
    set_hik_dir(args.hik_dir)
    set_hoim3_dir(args.hoim3_dir)

    model_dir = join(get_output_dir(), args.exp_name)
    if args.setting == "hoim3_2s":
        from social_diffusion.datasets.hoim3 import get_hoim3_local_dataset

        print(f"Training OCSD ({args.setting}) on HOI-M3 -> {model_dir}")
        ds_train, _, _ = get_hoim3_local_dataset(n_frames=args.n_frames, n_in=args.n_in)
    else:
        from social_diffusion.datasets.kitchen import get_kitchen_local_dataset

        print(f"Training OCSD ({args.setting}) on HiK -> {model_dir}")
        ds_train, _, _ = get_kitchen_local_dataset(n_frames=args.n_frames, n_in=args.n_in)

    train_socdiff(
        model_dir=model_dir,
        ds_train=ds_train,
        n_in=args.n_in,
        n_frames=args.n_frames,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        setting=args.setting,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()

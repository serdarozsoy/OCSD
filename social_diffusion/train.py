import os
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm
from social_diffusion import (
    create_training_dir,
    get_device,
    get_number_of_processes,
)  # noqa E501
from social_diffusion.diffusion import GaussianDiffusion
from social_diffusion.datasets.dataset import dynamic_person_collate

from social_diffusion.model import MotionModel
from social_diffusion.ema import EMA
from os.path import join, isdir

# from os import listdir
import numpy as np
import time



time_str = time.strftime("%Y%m%d-%H%M%S")


def load_socdiff(
    model_dir: str,
    n_in: int,
    n_frames: int,
    hidden_dim: int,
    epoch: int,
    skel,
    #n_person: int,
    device,
    *,
    objective="pred_x0",
    setting="hik_2s",
):
    assert isdir(model_dir)
    fname_model = join(model_dir, f"model_{epoch-1}.pt")
    fname_ema = join(model_dir, f"ema_{epoch-1}.pt")

    model = MotionModel(
        n_in=n_in, n_frames=n_frames, skel=skel, hidden_dim=hidden_dim, setting=setting
    )  # noqa E501
    diffusion = GaussianDiffusion(
        model,
        #n_person=n_person,
        n_in=n_in,
        n_frames=n_frames,
        objective=objective,
    ).to(device)
    ema_update_every = 5 #10
    ema_decay = 0.995
    ema_diffusion = EMA(
        diffusion, beta=ema_decay, update_every=ema_update_every
    )  # noqa E501

    # ema_*.pt also stores the online model weights (EMA.online_model.model is
    # `model`), so model_*.pt is optional and only loaded if it exists.
    if os.path.isfile(fname_model):
        model.load_state_dict(torch.load(fname_model, map_location=device))
    ema_diffusion.load_state_dict(torch.load(fname_ema, map_location=device))

    return model, ema_diffusion

# --- ADDED: load the best model ---
    
def load_socdiff_best(
    model_dir: str,
    n_in: int,
    n_frames: int,
    hidden_dim: int,
    epoch: int,
    skel,
    #n_person: int,
    device,
    *,
    objective="pred_x0",
    setting="hik_2s",
    #objective="pred_noise",  # Changed to "pred_noise" 
):
    assert isdir(model_dir)
    fname_model = join(model_dir, f"model_best.pt")
    fname_ema = join(model_dir, f"ema_best.pt")

    model = MotionModel(
        n_in=n_in, n_frames=n_frames, skel=skel, hidden_dim=hidden_dim, setting=setting
    )  # noqa E501
    diffusion = GaussianDiffusion(
        model,
        #n_person=n_person,
        n_in=n_in,
        n_frames=n_frames,
        objective=objective,
    ).to(device)
    ema_update_every = 5 #10
    ema_decay = 0.995
    ema_diffusion = EMA(
        diffusion, beta=ema_decay, update_every=ema_update_every
    )  # noqa E501

    # ema_*.pt also stores the online model weights (EMA.online_model.model is
    # `model`), so model_*.pt is optional and only loaded if it exists.
    if os.path.isfile(fname_model):
        model.load_state_dict(torch.load(fname_model, map_location=device))
    ema_diffusion.load_state_dict(torch.load(fname_ema, map_location=device))

    return model, ema_diffusion

# -----------------------------------------------------------

def train_socdiff(
    model_dir: str,
    ds_train,
    n_in,
    n_frames,
    #n_person,
    *,
    batch_size=64,
    epochs=50,
    hidden_dim=256,
    device=None,
    tqdm_over_epochs=False,
    save_optimizer=False,
    setting="hik_2s",
    lr=3e-4,
):
    """
    Train SocialDiffusion
    :param transform_batch_fn: def transform_batch_fn(batch) -> batch
    :param extra_loss_fn: def extra_loss_fn(batch, model_out, ds_train) ->
        loss (scalar)
    """
    train_lr = lr  # 2 s model: 3e-4, 10 s model: 1e-4

    print(f"Train SocDiff: {model_dir}")
    create_training_dir(model_dir)

    # --- ADDED: CSV file setup ---
    # Define the path for the loss log file
    loss_txt_path = join(model_dir, f"training_loss{time_str}.txt")
    # Create the file and write a header row
    with open(loss_txt_path, 'w') as f:
        f.write("epoch,average_loss,glob_pos_loss,glob_rot_loss,loc_joint_loss\n")
    # --------------------------------


    print(f"#train: {len(ds_train):,}")

    if device is None:
        device = get_device()
    objective = "pred_x0"

    model = MotionModel(
        n_in=n_in, n_frames=n_frames, skel=ds_train.skel, hidden_dim=hidden_dim, setting=setting
    )
    num_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    # logger.info(f"#params: {num_params:,} (hidden: {hidden_dim})")
    print(f"#params: {num_params:,} (hidden: {hidden_dim})")

    dl = DataLoader(
        ds_train,
        batch_size=batch_size,
        num_workers=get_number_of_processes(),
        shuffle=True,
        collate_fn=dynamic_person_collate  ### USE THE CUSTOM FUNCTION HERE ###
    )

    adam_betas = (0.9, 0.99)
    diffusion = GaussianDiffusion(
        model,
        #n_person=n_person,
        n_in=n_in,
        n_frames=n_frames,
        objective=objective,
    ).to(device)

    opt = Adam(diffusion.parameters(), lr=train_lr, betas=adam_betas)

    ema_update_every = 5 #10
    ema_decay = 0.995
    ema_diffusion = EMA(
        diffusion, beta=ema_decay, update_every=ema_update_every
    )  # noqa E501


    # --- ADDED: Initialize a variable to track the best loss ---
    best_loss = float('inf')
    # -----------------------------------------------------------

    for epoch in (
        pbar_epoch := tqdm(
            range(0, epochs),
            position=0,
            leave=True,
            disable=not tqdm_over_epochs,  # noqa E501
        )
    ):
        total_losses = []
        total_glob_pos_losses = []
        total_glob_rot_losses = []
        total_loc_joint_losses = []
        for batch in (
            pbar := tqdm(dl, position=0, leave=True, disable=tqdm_over_epochs)
        ):
            for k in batch.keys():
                #print(f"batch[{k}] type: {type(batch[k])}")
                batch[k] = batch[k].to(device)

            loss, model_out, glob_pos_loss, glob_rot_loss, loc_joint_loss  = diffusion(batch)

            loss.backward()



            opt.step()
            opt.zero_grad()

            total_losses.append(loss.item())
            total_glob_pos_losses.append(glob_pos_loss.item())
            total_glob_rot_losses.append(glob_rot_loss.item())
            total_loc_joint_losses.append(loc_joint_loss.item())



            if tqdm_over_epochs:
                pbar_epoch.set_description(
                    "epoch %04d loss %0.5f glob_pos_loss %0.5f glob_rot_loss %0.5f loc_joint_loss %0.5f" % (epoch, np.mean(total_losses), np.mean(total_glob_pos_losses), np.mean(total_glob_rot_losses), np.mean(total_loc_joint_losses))
                )
            else:
                pbar.set_description(
                    "epoch %04d loss %0.5f glob_pos_loss %0.5f glob_rot_loss %0.5f loc_joint_loss %0.5f" % (epoch, np.mean(total_losses), np.mean(total_glob_pos_losses), np.mean(total_glob_rot_losses), np.mean(total_loc_joint_losses))
                )

            ema_diffusion.update()


        # --- ADDED: Calculate and save loss at the end of the epoch ---
        epoch_avg_loss = np.mean(total_losses)
        epoch_avg_glob_pos_loss = np.mean(total_glob_pos_losses)
        epoch_avg_glob_rot_loss = np.mean(total_glob_rot_losses)
        epoch_avg_loc_joint_loss = np.mean(total_loc_joint_losses)

        # Append the epoch and loss to the TXT file using an f-string
        with open(loss_txt_path, 'a') as f:
            f.write(f"{epoch + 1},{epoch_avg_loss:.5f},{epoch_avg_glob_pos_loss:.5f},{epoch_avg_glob_rot_loss:.5f},{epoch_avg_loc_joint_loss:.5f}\n")
        # -----------------------------------------------------------------           

        # --- ADDED: Save the best model if the current loss is the smallest ---
        if epoch_avg_loss < best_loss:
            best_loss = epoch_avg_loss
            print(f"New best model found at epoch {epoch + 1} with loss {best_loss:.5f}. Saving model...")
            
            # Define file paths for the best model
            fname_model_best = join(model_dir, "model_best.pt")
            fname_ema_best = join(model_dir, "ema_best.pt")
            
            # Save the state dictionaries
            torch.save(model.state_dict(), fname_model_best)
            torch.save(ema_diffusion.state_dict(), fname_ema_best)
            
            if save_optimizer:
                fname_opt_best = join(model_dir, "opt_best.pt")
                torch.save(opt.state_dict(), fname_opt_best)
        # --------------------------------------------------------------------

        if (epoch + 1) % 30 == 0:
            print(
                f"epoch {epoch} loss {np.mean(total_losses):0.5f} "
                f"lr {opt.param_groups[0]['lr']:.2e}"
            )

            fname_model = join(model_dir, f"model_{epoch}.pt")
            fname_ema = join(model_dir, f"ema_{epoch}.pt")
            fname_opt = join(model_dir, f"opt_{epoch}.pt")
            torch.save(model.state_dict(), fname_model)
            torch.save(ema_diffusion.state_dict(), fname_ema)
            if save_optimizer:
                torch.save(opt.state_dict(), fname_opt)

    ema_diffusion.eval()
    diffusion.eval()
    return {
        "model": model,
        "diffusion": diffusion,
        "ema_diffusion": ema_diffusion,
        "ds_train": ds_train,
        "n_in": n_in,
        "n_frames": n_frames,
    }
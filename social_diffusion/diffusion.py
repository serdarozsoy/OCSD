"""
https://github.com/lucidrains/denoising-diffusion-pytorch
"""
import math
from collections import namedtuple
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from einops import reduce, repeat, rearrange
from social_diffusion.skeleton import Skeleton
from torch import nn
import numpy.linalg as la
from tqdm import tqdm
from social_diffusion.transforms.rotation import rot3d

ModelPrediction = namedtuple("ModelPrediction", ["pred_noise", "pred_x_start"])


def overwrite(inpainting_mask, P_source, P_target):
    """
    P_source -> P_target

    :param inpainting_mask: {b x t x p x jd}
    :param P_source: {b x t x p x jd}
    :param P_target: {b x t x p x jd}
    """
    assert P_source.shape == P_target.shape
    # assert P_source.shape == inpainting_mask.shape
    b, t, p, jd = P_source.shape

    flat_mask = rearrange(inpainting_mask, "b t p jd -> (b t p jd)")

    indices = np.nonzero(flat_mask)[0]

    P_source_flat = rearrange(P_source, "b t p jd -> (b t p jd)")
    P_target_flat = rearrange(P_target, "b t p jd -> (b t p jd)")

    P_target_flat[indices] = P_source_flat[indices]
    return rearrange(P_target_flat, "(b t p jd) -> b t p jd", b=b, t=t, p=p, jd=jd)


class DiffusionModel(nn.Module):
    """
    Template model for the diffusion process
    """

    def __init__(
        self,
        skel: Skeleton,
    ):
        super().__init__()
        self._skel = skel

    def skel(self):
        return self._skel

    def jd(self):
        return self._skel.n_joints * 3

    def forward(self, X_0, X_t, batch):
        raise NotImplementedError("Nope")


def exists(x):
    return x is not None


def identity(t, *args, **kwargs):
    return t


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def l2norm(t):
    return F.normalize(t, dim=-1)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = (
        torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    )  # noqa E501
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model: DiffusionModel,
        *,
        n_in: int,
        n_frames: int,
        #n_person: int,
        timesteps=1000,
        sampling_timesteps=None,
        loss_type="l1",
        objective="pred_noise",
        beta_schedule="cosine",
        # p2 loss weight, from https://arxiv.org/abs/2204.00227 -
        #    0 is equivalent to weight of 1 across time - 1. is recommended
        p2_loss_weight_gamma=0.0,
        p2_loss_weight_k=1,
        ddim_sampling_eta=1.0,
        # same_noise_for_all_dims=False,
        # additional_loss_fn=None,
    ):
        super().__init__()
        self.model = model


        self.n_in = n_in
        assert n_frames > n_in

        self.n_frames = n_frames
        #self.n_person = n_person

        self.objective = objective
        print(f"Diffusion objective: {self.objective}")

        assert objective in {
            "pred_noise",
            "pred_x0",
        }, "objective must be either pred_noise (predict noise) or pred_x0(predict image start)"  # noqa E501

        if beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown beta schedule {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        (timesteps,) = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        # sampling related parameters

        self.sampling_timesteps = default(
            sampling_timesteps, timesteps
        )  # default num sampling timesteps to number of timesteps at training

        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # helper function to register buffer from float64 to float32

        def register_buffer(name, val):
            return self.register_buffer(name, val.to(torch.float32))

        register_buffer("betas", betas)
        register_buffer("alphas_cumprod", alphas_cumprod)
        register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        register_buffer(
            "log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod)
        )  # noqa E501
        register_buffer(
            "sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod)
        )  # noqa E501
        register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1)
        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        # noqa E501, above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        register_buffer("posterior_variance", posterior_variance)

        # noqa E501, below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        register_buffer(
            "posterior_log_variance_clipped",
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1.0 - alphas_cumprod),  # noqa E501
        )

        # calculate p2 reweighting

        register_buffer(
            "p2_loss_weight",
            (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod))
            ** -p2_loss_weight_gamma,
        )

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return (
            posterior_mean,
            posterior_variance,
            posterior_log_variance_clipped,
        )  # noqa E501



    def model_predictions(self, x, t, batch, x_cond, clip_x_start=False):
        # The UNet model expects 'X_cond' (the clean past), not 'X_0'.
        # We also need 'batch' for the presence masks, even at inference time.
        model_output = self.model(X_t=x, time=t, batch=batch, X_cond=x_cond)


        maybe_clip = (
            partial(torch.clamp, min=-1.0, max=1.0)
            if clip_x_start
            else identity
        )

        if self.objective == "pred_noise":
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)
            x_start = maybe_clip(x_start)

        elif self.objective == "pred_x0":
            x_start = model_output
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        return ModelPrediction(pred_noise, x_start)

    def p_mean_variance(self, x, t, batch, x_cond, clip_denoised=False):
        # Renamed 'x_0' to 'x_cond' to match the new signature
        preds = self.model_predictions(x=x, t=t, batch=batch, x_cond=x_cond)

        
        x_start = preds.pred_x_start

        if clip_denoised:
            x_start.clamp_(-1.0, 1.0)

        (
            model_mean,
            posterior_variance,
            posterior_log_variance,
        ) = self.q_posterior(
            x_start=x_start, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance, x_start


    @torch.no_grad()
    def p_sample(
        self,
        x,
        t: int,
        # This must be x_cond (the clean past), NOT x_0 (the full ground truth)
        x_cond: torch.Tensor, 
        batch: torch.Tensor,
        clip_denoised=False,
        init_rand=None,
    ):
        batched_times = torch.full(
            (x.shape[0],), t, device=x.device, dtype=torch.long
        )


        # Call p_mean_variance with the correct signature (x_cond, batch)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(
            x=x,
            t=batched_times,
            x_cond=x_cond,       # Pass x_cond
            batch=batch,         # Pass batch
            clip_denoised=clip_denoised,
        )

        if init_rand is None:
            noise = (
                torch.randn_like(x) if t > 0 else 0.0
            )  # no noise if t == 0
        else:
            noise = init_rand
            
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start




    # # --- THIS IS WORKING ---
    # @torch.no_grad()
    # def p_sample_loop(
    #     self, 
    #     shape, 
    #     X_cond, 
    #     batch, 
    #     return_all_steps=False, 
    #     n_diffusion_steps=-1
    # ):
    #     """
    #     This is the CORRECTED inpainting loop.
    #     It trusts the model (p_sample) to handle conditioning.
    #     """
    #     device = self.betas.device
    #     b = shape[0]

    #     # 1. Start from PURE noise for the *full* sequence.
    #     img = torch.randn(shape, device=device)
    #     Imgs = []

    #     if return_all_steps:
    #         Imgs.append(img.clone().cpu().numpy())

    #     n_diffusion_steps = (
    #         n_diffusion_steps if n_diffusion_steps > 0 else self.num_timesteps
    #     )
        
    #     # 3. Loop from T down to 0
    #     for t in tqdm(
    #         reversed(range(0, n_diffusion_steps)),
    #         desc="Sampling loop",
    #         total=n_diffusion_steps,
    #     ):
    #         # 4. Call p_sample.
    #         #    - 'img' is the full x_t
    #         #    - 'X_cond' is the clean x_0_past
    #         #    The model.forward() call inside p_sample will
    #         #    correctly build the [clean_past | noisy_future] input.
    #         img, x_start = self.p_sample(
    #             x=img, 
    #             t=t, 
    #             x_cond=X_cond, 
    #             batch=batch, 
    #             clip_denoised=False
    #         )
    #         # in GaussianDiffusion.p_sample_loop, inside the t-loop, right after you compute `img`:
    #         batched_times = torch.full((b,), t, device=device, dtype=torch.long)
    #         # forward-diffuse the clean past to timestep t (no noise argument means deterministic)
    #         x_cond_t = self.q_sample(X_cond, batched_times, noise=None)   # shape: (b, n_in, p, jd)
    #         img[:, :self.n_in, :, :] = x_cond_t                           # HARD constraint on the past

    #         if return_all_steps:
    #             Imgs.append(img.clone().cpu().numpy())

    #     # 5. Final masking
    #     presence_mask = batch["mask"].unsqueeze(-1).to(img.device)
    #     img = img * presence_mask

    #     if return_all_steps:
    #         Imgs.append(img.cpu().numpy())
    #         return Imgs

    #     return img
    # diffusion.py  --- inside GaussianDiffusion.p_sample_loop()

    @torch.no_grad()
    def p_sample_loop(self, shape, X_cond, batch, return_all_steps=False, n_diffusion_steps=-1):
        device = self.betas.device
        b = shape[0]
        img = torch.randn(shape, device=device)
        Imgs = [img.clone().cpu().numpy()] if return_all_steps else None

        n_diffusion_steps = n_diffusion_steps if n_diffusion_steps > 0 else self.num_timesteps

        # --- NEW: draw a single z_past per sample; reuse across t ---
        z_past = torch.randn_like(X_cond)  # (B, n_in, P, JD)

        for t in tqdm(reversed(range(0, n_diffusion_steps)), total=n_diffusion_steps, desc="Sampling loop"):
            img, x_start = self.p_sample(
                x=img, t=t, x_cond=X_cond, batch=batch, clip_denoised=False
            )

            # coherent stochastic past, consistent with training forward process
            batched_times = torch.full((b,), t, device=device, dtype=torch.long)
            sqrt_ab = extract(self.sqrt_alphas_cumprod, batched_times, X_cond.shape)
            sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, batched_times, X_cond.shape)
            x_cond_t = sqrt_ab * X_cond + sqrt_om * z_past
            img[:, :self.n_in] = x_cond_t

            if return_all_steps:
                Imgs.append(img.clone().cpu().numpy())

        img = img * batch["mask"].unsqueeze(-1).to(img.device)
        return Imgs if return_all_steps else img


    @torch.no_grad()
    def sample(self, X_cond, batch, return_all_steps=False, n_diffusion_steps=-1):
        """
        Main entry point for inpainting/generation.
        :param X_cond: {b x n_in x p x jd} The clean past motion.
        :param batch: Dictionary containing at least "mask" {b x n_frames x p}.
        :param return_all_steps: Whether to return intermediate steps.
        :param n_diffusion_steps: Number of steps to run (default: all).
        """
        device = self.betas.device
        b, n_in, p, jd = X_cond.shape
        n_frames = self.n_frames # Total frames (past + future)

        # --- Validation ---
        assert n_in == self.n_in, f"X_cond has {n_in} frames, but model expects {self.n_in}"
        if "mask" not in batch:
            raise ValueError("Batch dictionary must contain 'mask' for sampling.")
        assert batch['mask'].shape[0] == b, "Batch size mismatch between X_cond and mask."
        assert batch['mask'].shape[1] == n_frames, \
            f"Batch mask has {batch['mask'].shape[1]} frames, but model expects {n_frames}"
        # --- End Validation ---
        if "objects" not in batch:
            raise ValueError("Batch dictionary must contain 'objects' for sampling.")

        # Move inputs to the correct device
        X_cond = X_cond.to(device)
        # Ensure mask is on device for the UNet
        batch['mask'] = batch['mask'].to(device)
        # Ensure objects are on device for the UNet
        batch['objects'] = batch['objects'].to(device)

        shape = (b, n_frames, p, jd)

        # Select the correct loop
        sample_fn = (
            self.p_sample_loop 
            if not self.is_ddim_sampling 
            else self.ddim_sample # (You will need to update ddim_sample similarly)
        )

        return sample_fn(
            shape, 
            X_cond, 
            batch, 
            return_all_steps=return_all_steps,
            n_diffusion_steps=n_diffusion_steps
        )



    def q_sample(self, x_start, t, noise=None):
        """
        :param x_start: {n_batch x n_frames x n_person x dim}
        """
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise  # noqa E501
        )

    @property
    def loss_fn(self):
        if self.loss_type == "l1":
            return F.l1_loss
        elif self.loss_type == "l2":
            return F.mse_loss
        else:
            raise ValueError(f"invalid loss type {self.loss_type}")

    # In class GaussianDiffusion within diffusion.py

    def p_losses(self, P_out, t, batch, noise=None):
        """
        Calculates the loss for a given batch.
        :param P_out: {n_batch x n_frames x n_person x jd}
        """
        x_start = P_out
        noise = default(noise, lambda: torch.randn_like(x_start))

        # 1. Get the noised sample
        x_t = self.q_sample(x_start=x_start, t=t, noise=noise)

        # 2. Create the conditioning tensor
        # This tensor contains the clean past and is zeroed-out for the future.
        # This is the "prompt" for our model.
        #cond_past = x_start.clone()
        # cond_past[:, self.n_in:, :, :] = 0  # Zero out the future frames
        cond_past = x_start[:, :self.n_in, :, :].clone()

        # 3. Get the model's prediction
        # CHANGED: Pass `cond_past` instead of the full `x_start`
        model_out = self.model(X_t=x_t, time=t, batch=batch, X_cond=cond_past)
        
        # 4. Determine the target for the model's prediction
        if self.objective == "pred_noise":
            target = noise
        elif self.objective == "pred_x0":
            target = x_start
        else:
            raise ValueError(f"unknown objective {self.objective}")

        # 5. Compute the loss
        loss = self.loss_fn(model_out, target, reduction="none")

        # 6. Optional but recommended: Only calculate loss on the future frames
        future_mask = torch.zeros_like(loss)
        future_mask[:, self.n_in:, :, :] = 1.0
        loss = loss * future_mask # This focuses the model on getting the prediction right

        # 7. Applying the presence mask
        mask = batch["mask"].unsqueeze(-1).to(target.device)  # Shape: (b, t, p, 1)
        B, T, P, jd = loss.shape
        masked_loss = loss * mask  # Zero out loss for absent individuals


        # 8. Calculate number of valid positions for each component
        future_mask = torch.zeros_like(loss, dtype=torch.bool)
        future_mask[:, self.n_in:, :, :] = True
        # Combined mask where we will actually calculate loss
        valid_mask = mask & future_mask
        # Shape: (b, t, p, jd)
        num_valid_pos = (valid_mask[:, :, :, :3]).sum().clamp(min=1)
        num_valid_rot = (valid_mask[:, :, :, 3:6]).sum().clamp(min=1)
        num_valid_joint = (valid_mask[:, :, :, 6:]).sum().clamp(min=1)

        # 9. Calculate the mean loss for each component by dividing the sum by the correct count
        glob_pos_loss = masked_loss[:, :, :, :3].sum() / num_valid_pos
        glob_rot_loss = masked_loss[:, :, :, 3:6].sum() / num_valid_rot
        loc_joint_loss = masked_loss[:, :, :, 6:].sum() / num_valid_joint

        # 10. The final loss is the sum of the correctly averaged component losses
        final_loss = glob_pos_loss + glob_rot_loss + loc_joint_loss

        return final_loss, model_out, glob_pos_loss.detach(), glob_rot_loss.detach(), loc_joint_loss.detach()

    def forward(self, batch, *args, **kwargs):
        """
        :param P_in: {n_batch x n_frames x 3 x 57}
        """
        P_out = batch["X_0"]
        b = P_out.size(0)
        device = P_out.device

        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()

        return self.p_losses(P_out, t, batch, *args, **kwargs)


    def predict(
        self,
        P: np.ndarray,
        mask: np.ndarray,
        ds_train,
        *,
        device=None,
        n_in=-1,
        n_samples=1,
        after_create_batch_entry_fn=None,
        before_undo_standardization_fn=None,
        before_undo_batch_entry_fn=None,
        n_diffusion_steps=-1,
        objects_world=None,      # <<< NEW optional argument: world/object data (np.ndarray or torch)        
    ):
        skel = self.model.skel()
        if device is None:
            device = torch.device("cuda:0")

        # --- Input Validation ---
        assert isinstance(P, np.ndarray)
        assert isinstance(mask, np.ndarray)
        if len(P.shape) != 3 or P.shape[2] != skel.jd_without_normalization():
            raise ValueError(f"Unexpected shape for P: {P.shape}")
        if P.shape[:2] != mask.shape:
            raise ValueError(f"Shape mismatch between P {P.shape[:2]} and mask {mask.shape}")

        if n_in == -1:
            n_in = self.n_in

        # --- Prepare Data  ---
        
        # 1. Apply dataset-specific preprocessing (e.g., local->global)
        #    This is run on the *full* P (past + future placeholder)
        #    to get the 'undo_data' needed for postprocessing.
        P_processed, undo_data = ds_train.create_batch_entry(P)
        
        if after_create_batch_entry_fn is not None:
            P_processed = after_create_batch_entry_fn(P_processed)

        # 2. Apply global standardization (e.g., Z-score)
        P_norm = ds_train.do_standardization(P_processed)
        P_norm_torch = torch.from_numpy(P_norm).to(device).unsqueeze(0) # (1, t, p, jd)
        
        # 3. Prepare the mask tensor
        mask_tensor = torch.from_numpy(mask).to(device).unsqueeze(0).bool() # (1, t, p)

        # 4. Repeat for n_samples
        if n_samples > 1:
            P_norm_torch = repeat(P_norm_torch, "b t p jd -> (s b) t p jd", s=n_samples)
            mask_tensor = repeat(mask_tensor, "b t p -> (s b) t p", s=n_samples)
        
        # 5. Extract the *clean past* from the normalized tensor.
        #    This will be our 'X_cond'.
        X_cond_torch = P_norm_torch[:, :n_in, :, :].clone()
    

    
        # --- prepare objects batch (if provided) ---
        # Expected shapes for objects_world:
        #  - (n_objects, D) or (b, n_objects, D)
        objects_batch = None
        if objects_world is not None:
            # If numpy -> leave as numpy; MotionModel.forward will convert if needed.
            # Normalize shapes into (batch, n_objects, D) where batch == P_norm.shape[0]
            batch_b = P_norm_torch.shape[0]  # equals n_samples (or 1)
            ow = objects_world
            ow1 = torch.from_numpy(ow).to(device) if isinstance(ow, np.ndarray) else ow.to(device)
            if ow1.ndim == 2:
                ow1 = ow1.unsqueeze(0)
                if batch_b == 1:
                    objects_batch = ow1
                else:
                    objects_batch = ow1.repeat(batch_b, 1, 1)
            elif ow1.ndim == 3:
                if ow1.shape[0] == batch_b:
                    objects_batch = ow1
                elif ow1.shape[0] == 1 and batch_b > 1:
                    objects_batch = ow1.repeat(batch_b, 1, 1)
                else:
                    raise ValueError(
                        f"objects_world batch dim ({ow1.shape[0]}) does not match prediction batch ({batch_b})."
                    )
            else:
                raise ValueError("objects_world must be shape (n_objects, D) or (b, n_objects, D).")    


        # 6. Create the 'batch' dict, which *only* contains the mask.
        #    Our new UNet and sample loop expect this.
        batch_dict = {"mask": mask_tensor}
        if objects_batch is not None:
            batch_dict["objects"] = objects_batch
            # Convert to torch tensor on device
            # objects_tensor = torch.from_numpy(objects_batch).to(device)
            # print("Objects tensor shape in predict:", objects_tensor.shape)
            # batch_dict["objects"] = objects_tensor
            batch_dict["objects_mask"] = torch.ones(
                objects_batch.shape[:-1], dtype=torch.bool, device=device
            ) # assume all objects present
            #print("Objects mask shape in predict:", batch_dict["objects_mask"].shape)
        # --- Call Model (Updated Call) ---
        
        # 7. Call the *correct* sample function: `self.sample`
        #    We are replacing `self.sample_with_input`.
        Os = self.sample(
            X_cond_torch,   # Argument 1: The clean past
            batch_dict,     # Argument 2: The batch dict with mask
            n_diffusion_steps=n_diffusion_steps,
            return_all_steps=False,
        )
        
        O = Os if torch.is_tensor(Os) else Os[-1]
        #O = Os[-1] # Get the final denoised tensor

        # --- Undo Transformations (Correct, minor hook check) ---
        mask_np = mask_tensor.cpu().numpy()
        P_out_all_samples = []

        for ii in range(len(O)):
            sample_output = O[ii] # This is a Tensor (n_frames, p, jd)
            sample_mask = mask_np[ii] # This is a NumPy array (n_frames, p)

            # --- Handle hooks (if any) ---
            if before_undo_standardization_fn is not None:
                # Note: This hook's signature might need updating
                # as it now receives `batch_dict`
                sample_output = before_undo_standardization_fn(
                    sample_output, batch_dict, O, Os, ii
                )

            # 1. Undo standardization
            #    (We assume ds_train.undo_standardization can handle a torch.Tensor)
            unstandardized_data = ds_train.undo_standardization(sample_output, mask=sample_mask)
            # unstandardized_data is now a NumPy array

            if np.isnan(unstandardized_data).any() or np.isinf(unstandardized_data).any():
                raise ValueError("NaN or Inf detected in unstandardized_data")
            
            # --- Handle hooks (if any) ---
            if before_undo_batch_entry_fn is not None:
                unstandardized_data = before_undo_batch_entry_fn(
                    unstandardized_data, undo_data, mask=sample_mask
                )
                
            # 2. Undo local coordinate transformation
            final_output_sample = ds_train.undo_batch_entry(unstandardized_data, undo_data, mask=sample_mask)

            if np.isnan(final_output_sample).any() or np.isinf(final_output_sample).any():
                raise ValueError("NaN or Inf detected in final_output_sample")
            
            # 3. Final safety masking
            final_output_sample = final_output_sample * np.expand_dims(sample_mask, axis=-1)

            if np.isnan(final_output_sample).any() or np.isinf(final_output_sample).any():
                raise ValueError("NaN or Inf detected in final_output_sample after masking")

            P_out_all_samples.append(final_output_sample)

        return np.array(P_out_all_samples, dtype=np.float32)
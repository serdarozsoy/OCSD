import numpy as np


def forecast(ema_diffusion, ds_train, Seq: np.ndarray, n_in: int, objects_world: np.ndarray,
             *, n_samples=4):
    """
    Sample `n_samples` futures for all people of one scene.

    :param Seq: observed motion, shape (n_in, n_real_person, jd_raw)
    :param objects_world: objects at the last observed frame, shape (n_objects, d_obj)
    :return: (n_samples, n_frames, n_person, jd_raw); the first n_in frames are the observation
    """
    n_frames = ema_diffusion.ema_model.n_frames
    n_person = Seq.shape[1]
    jd_raw = Seq.shape[2]

    assert Seq.shape[0] == n_in, f"Input sequence length {Seq.shape[0]} must match n_in {n_in}"
    n_real_person = Seq.shape[1]

    # [clean past | placeholder future (last observed frame repeated)]
    P = np.zeros((n_frames, n_person, jd_raw), dtype=np.float32)
    P[:n_in, :n_real_person, :] = Seq
    last_known_frame = P[n_in - 1]
    P[n_in:] = last_known_frame[np.newaxis, :, :]

    # presence mask: observed for the past, last observed state propagated to the future
    mask = np.zeros((n_frames, n_person), dtype=np.uint8)
    past_mask = (np.abs(P[:n_in]).sum(axis=2) > 0).astype(np.uint8)
    mask[:n_in] = past_mask
    last_known_mask_state = past_mask[n_in - 1, :]
    mask[n_in:] = np.repeat(last_known_mask_state[np.newaxis, :], n_frames - n_in, axis=0)

    Seq_hat = ema_diffusion.ema_model.predict(
        P,
        mask,
        ds_train=ds_train,
        n_samples=n_samples,
        n_in=n_in,
        device=ema_diffusion.ema_model.betas.device,
        objects_world=objects_world,
    )

    # guarantee the observed past is untouched
    P_batched = np.repeat(P[np.newaxis, ...], n_samples, axis=0)
    Seq_hat[:, :n_in, :, :] = P_batched[:, :n_in, :, :]
    return Seq_hat

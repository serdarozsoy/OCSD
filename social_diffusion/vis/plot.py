# plot.py: render predicted vs. ground-truth multi-person motion inside a HiK kitchen

from os.path import join
import matplotlib.pylab as plt
import numpy as np
from einops import rearrange
from mpl_toolkits import mplot3d  # noqa E501
from social_diffusion.skeleton import Skeleton
from social_diffusion.vis import create_vis_path_local, to_mp4
from tqdm import tqdm

def plot_seq(
    seq,
    kitchen,
    path: str,
    skel: Skeleton,
    *,
    seq_gt=None,  # **IMPROVEMENT**: Added optional ground truth sequence parameter
    predict_from_frame: int = -1,
    to_video: bool = True,
    figsize: int = 10,
    noaxis: bool = True,
    is_group: bool = False,
    alpha: float = 1.0,
    linewidth: float = 3.0,
    keep_past_frames: bool = False,
    plot_jids: bool = False,
    mark_origin=False,
    target_id=None,
):
    """
    Generates an animation of a motion sequence, now with an optional ground truth overlay.
    :param seq: The predicted motion sequence {n_frames x n_people x jd}
    :param seq_gt: The ground truth motion sequence {n_frames x n_people x jd}
    """
    create_vis_path_local(path)

    # Reshape the predicted sequence
    if is_group:
        if len(seq.shape) == 3 or len(seq.shape) == 4:
            Seq_list = [skel.fix_shape(seq[:, pid], unroll_jd=True) for pid in range(seq.shape[1])]
            seq = rearrange(np.array(Seq_list, dtype=np.float32), "p t j d -> t p j d")
        else:
            raise ValueError(f"Unexpected shape for predicted group sequence: {seq.shape}")
    else:
        seq = skel.fix_shape(seq, unroll_jd=True)

    # **IMPROVEMENT**: Reshape the ground truth sequence if it exists
    seq_gt_processed = None
    if seq_gt is not None:
        if is_group:
            Seq_gt_list = [skel.fix_shape(seq_gt[:, pid], unroll_jd=True) for pid in range(seq_gt.shape[1])]
            seq_gt_processed = rearrange(np.array(Seq_gt_list, dtype=np.float32), "p t j d -> t p j d")
        else:
            seq_gt_processed = skel.fix_shape(seq_gt, unroll_jd=True)
        
        # A critical sanity check for publication-quality work
        if seq_gt_processed.shape != seq.shape:
            raise ValueError(
                f"Shape mismatch! Prediction shape {seq.shape} must equal GT shape {seq_gt_processed.shape}."
            )

    n_frames = len(seq)
    if predict_from_frame == -1:
        predict_from_frame = n_frames + 1

    fig = plt.figure(figsize=(figsize, figsize))
    ax = fig.add_subplot(111, projection="3d")

    alphas_pred = np.linspace(0.1, alpha, num=n_frames) if keep_past_frames else [alpha] * n_frames

    # Determine the bounds for the axes based on BOTH sequences to prevent jitter
    combined_seq = np.concatenate([seq, seq_gt_processed], axis=0) if seq_gt_processed is not None else seq
    seq_flat = rearrange(combined_seq, "t p j d -> (t p) j d")

    for t in tqdm(range(n_frames), total=n_frames, leave=False, position=0):
        if not keep_past_frames:
            ax.clear()
        
        ax.set_title(f"Frame {t} (Prediction vs. Ground Truth)")
        if noaxis:
            ax.axis("off")

        if mark_origin:
            ax.plot([-1, 1], [0, 0], [0, 0], color="black", alpha=0.3)
            ax.plot([0, 0], [-1, 1], [0, 0], color="black", alpha=0.3)
            ax.plot([0, 0], [0, 0], [-1, 1], color="black", alpha=0.3)

        set_axis(ax, seq_flat, skel)
        kitchen.plot(ax, frame=t, alpha=max(0.1, alpha * 0.5), LW=1)

        # **IMPROVEMENT**: Render ground truth first as a semi-transparent reference
        if seq_gt_processed is not None:
            plot_pose(
                ax,
                seq_gt_processed[t],
                skel,
                left_color="gray",
                right_color="dimgray",
                center_color="lightgray",
                alpha=0.6,  # Make GT slightly transparent
                linewidth=linewidth - 1, # Make GT lines slightly thinner
                plot_jids=plot_jids,
                target_id=target_id,
            )

        # Determine colors for the predicted sequence (past vs. future)
        if t >= predict_from_frame:
            lcolor, rcolor = "orange", "green"
        else:
            lcolor, rcolor = "cornflowerblue", "salmon"
        
        # Render the predicted sequence on top
        plot_pose(
            ax,
            seq[t],
            skel,
            left_color=lcolor,
            right_color=rcolor,
            alpha=alphas_pred[t],
            linewidth=linewidth,
            plot_jids=plot_jids,
            target_id=target_id,
        )

        fname = join(path, "frame%05d.png" % t)
        plt.tight_layout()
        plt.savefig(fname, dpi=120) # Increase DPI for better quality
    
    plt.close(fig) # Free up memory

    if to_video:
        to_mp4(path)


def set_axis(ax, pose, skel: Skeleton):
    pose = skel.fix_shape(pose, unroll_jd=True)
    X, Y, Z = pose[:, :, 0], pose[:, :, 1], pose[:, :, 2]
    Xmin, Xmax = np.min(X), np.max(X)
    Ymin, Ymax = np.min(Y), np.max(Y)
    Zmin, Zmax = np.min(Z), np.max(Z)
    
    max_range = np.array([Xmax-Xmin, Ymax-Ymin, Zmax-Zmin]).max() / 2.0
    mid_x, mid_y, mid_z = (Xmax+Xmin)/2.0, (Ymax+Ymin)/2.0, (Zmax+Zmin)/2.0
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)


def plot_pose(
    ax,
    pose,
    skel: Skeleton,
    *,
    left_color="cornflowerblue",
    right_color="salmon",
    center_color="gray",
    plot_jids=False,
    alpha=1.0,
    linewidth=3,
    target_id=None,
):
    """
    Plots the skeletons for all persons in a single frame.
    The user-provided implementation for highlighting the target is excellent and remains unchanged.
    """
    pose = skel.fix_shape(pose, unroll_jd=True)
    n_persons = len(pose)
    alphas = alpha if isinstance(alpha, (list, np.ndarray)) else [alpha] * n_persons

    # Distinct color scheme for the target person to make them stand out
    target_left_color, target_right_color, target_center_color = "gold", "darkviolet", "black"

    for p_idx in range(n_persons):
        is_target = target_id is not None and p_idx == target_id
        
        # Use a thicker linewidth for the target person to make them pop
        current_linewidth = linewidth + 2 if is_target else linewidth
        
        # Select color scheme based on whether this is the target person
        l_col = target_left_color if is_target else left_color
        r_col = target_right_color if is_target else right_color
        c_col = target_center_color if is_target else center_color

        for j1, j2 in skel.skeleton:
            if j1 in skel.left_jids and j2 in skel.left_jids: color = l_col
            elif j1 in skel.right_jids and j2 in skel.right_jids: color = r_col
            else: color = c_col

            ax.plot(
                [pose[p_idx, j1, 0], pose[p_idx, j2, 0]],
                [pose[p_idx, j1, 1], pose[p_idx, j2, 1]],
                [pose[p_idx, j1, 2], pose[p_idx, j2, 2]],
                color=color,
                linewidth=current_linewidth,
                alpha=alphas[p_idx],
            )

    if plot_jids:
        for p_idx in range(n_persons):
            for jid, loc in enumerate(pose[p_idx]):
                ax.text(loc[0], loc[1], loc[2], str(jid))
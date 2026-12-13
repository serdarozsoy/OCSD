import numpy as np
import torch.nn.functional as F
from einops import rearrange
import torch
import numpy.linalg as la
import social_diffusion.transforms.rotation as rot
from social_diffusion import WeirdShapeError


class NormalizeDoesNotAllowZeroZError(ValueError):
    def __init__(self, msg):
        super().__init__(msg)



def undo_normalization_to_seq(seq, mu, R):
    """
    :param seq: {n_frames x 18 x 3}
    :param mu: {3}
    :param R: {3x3}
    """
    is_flat = False
    if len(seq.shape) == 2:
        is_flat = True
        seq = rearrange(seq, "t (j d) -> t j d", d=3)
    mu = np.expand_dims(np.expand_dims(np.squeeze(mu), axis=0), axis=0)
    R_T = np.transpose(R)
    seq = rot.apply_rotation_to_seq(seq, R_T)
    seq = seq + mu
    if is_flat:
        seq = rearrange(seq, "t j d -> t (j d)")
    return seq


def tn_get_normalization(left3d, right3d, allow_zero_z=False):
    """
    :param left3d: {n_batch x 3}
    :param right3d: {n_batch x 3}
    Get rotation + translation to center and face along the x-axis
    """
    # Detect padded persons (both left and right joints are zero)
    is_padded = torch.all(left3d == 0, dim=1) & torch.all(right3d == 0, dim=1)

    mu = (left3d + right3d) / 2
    mu[:, 2] = 0

    left2d = left3d[:, :2]
    right2d = right3d[:, :2]
    y = right2d - left2d

    # Avoid division-by-zero by setting y to [1, 0] for padded persons
    y = torch.where(
        is_padded.unsqueeze(1),
        torch.tensor([1.0, 0.0], device=y.device , dtype=y.dtype),
        y
    )

    #print("y shape:", y.shape)

    y = y / (torch.linalg.norm(y, dim=1, keepdims=True) + 0.0000001)
    a = y[:, 0]
    b = y[:, 1]
    angle = torch.atan2(b, a)

    #print("angle:", angle)

    R = rot.tn_rot3d_c(angle)

    # Force identity rotation for padded persons
    R = torch.where(
        is_padded.unsqueeze(1).unsqueeze(2),
        torch.eye(3, device=R.device).expand_as(R),
        R
    )

    #print("R:", R)
    #print("angle shape:", angle.shape)
    #print("R shape:", R.shape)

    return R, mu


def tn_batch_rotpoint_to_rvec(rotpoint, device=None):
    """ """
    is_numpy = False
    if isinstance(rotpoint, np.ndarray):
        is_numpy = True
        rotpoint = torch.from_numpy(rotpoint)
    if device is None:
        device = torch.device("cpu")
    if len(rotpoint.shape) != 2 or rotpoint.shape[1] != 3:
        raise ValueError(f"Weird rvec shape: {rotpoint.shape}")
    rotpoint = rotpoint.to(device)
    # I have tried disabling normalization, similar results
    rotpoint = rotpoint / torch.norm(rotpoint, dim=1, keepdim=True)
    a = rotpoint[:, 0]
    b = rotpoint[:, 1]
    angle = torch.atan2(b, a)
    R = rot.tn_rot3d_c(angle)
    rvec = matrix_to_axis_angle(R)
    if is_numpy:
        rvec = rvec.cpu().numpy()
    return rvec


def tn_batch_rvec_to_rotpoint(rvec, device=None):
    """
    converts the rotation vector into a 3d point (that lives on the xy plane)
    The 3d point does not exhibit discontinuities!
    :param rvec: {n_batch x 3}
    """
    is_numpy = False
    if isinstance(rvec, np.ndarray):
        is_numpy = True
        rvec = torch.from_numpy(rvec)
    if device is None:
        device = torch.device("cpu")

    if len(rvec.shape) != 2 or rvec.shape[1] != 3:
        raise ValueError(f"Weird rvec shape: {rvec.shape}")
    rvec = rvec.to(device)
    Rs = axis_angle_to_matrix(rvec)
    pos2d = torch.zeros_like(rvec)
    pos2d[:, 0] = 1
    rotpoint = torch.bmm(Rs, pos2d.unsqueeze(2)).squeeze(2)
    if is_numpy:
        rotpoint = rotpoint.cpu().numpy()
    return rotpoint


def tn_batch_normalize(
    Pose: np.ndarray,
    skel,
    *,
    return_transform=False,
    allow_zero_z=False,
    device=None,  # noqa E501
):
    """
    :param Pose: {n_batch x jd}
    """
    Pose = skel.fix_shape(Pose, unroll_jd=True)
    if device is None:
        device = torch.device("cpu")
    if isinstance(Pose, np.ndarray):
        Pose = torch.from_numpy(Pose)
    if not torch.is_tensor(Pose):
        raise ValueError("<Pose> must be a torch Tensor!")

    left_jid = skel.normalizing_left_jid
    #print("left_jid", left_jid)
    right_jid = skel.normalizing_right_jid
    #print("right_jid", right_jid)
    #print("Pose.shape before:", Pose.shape)
    Pose = Pose.to(device)
    # print("Pose.shape:", Pose.shape)
    Left3d = Pose[:, left_jid]
    Right3d = Pose[:, right_jid]


    Rs, Mus = tn_get_normalization(
        left3d=Left3d, right3d=Right3d, allow_zero_z=allow_zero_z
    )
    Pose = tn_framewise_transform(poses=Pose, mu=Mus, R=Rs)

    if return_transform:
        return Pose, Rs, Mus
    else:
        return Pose


def tn_framewise_transform(poses, mu, R):
    """
    :param poses: {n_batch x j x 3}
    :param mu: {n_batch x 3}
    :param R: {n_batch x 3x3}
    """
    n_batch = poses.size(0)
    is_flat = False
    #print("poses shape:", poses.shape)
    if len(poses.shape) == 2:
        is_flat = True
        poses = poses.reshape(n_batch, -1, 3)
    #print("mu shape:", mu.shape)
    mu = mu.unsqueeze(1)
    poses = poses - mu
    output_poses = poses @ R
    #print("output_poses shape:", output_poses.shape)
    if is_flat:
        output_poses = output_poses.reshape((n_batch, -1))
    #print("output_poses shape after flatten:", output_poses.shape)
    return output_poses


def tn_framewise_undo_transform(poses, mu, R):
    """
    :param poses: {n_batch x j x 3}
    :param mu: {n_batch x 3}
    :param R: {n_batch x 3x3}
    """
    n_batch = poses.size(0)
    is_flat = False
    if len(poses.shape) == 2:
        is_flat = True
        poses = poses.reshape(n_batch, -1, 3)
    R_T = torch.transpose(R, 1, 2)
    mu = mu.unsqueeze(1)
    poses = poses @ R_T
    output_poses = poses + mu
    if is_flat:
        output_poses = output_poses.reshape((n_batch, -1))
    return output_poses


# ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~
# --- we do not want to have dependency on pytorch3d! ---
# instead we just graft the functions from their repo!
# https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
# ALL CODE BELOW IS FROM PYTORCH3D!
# ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~ ~~


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as axis/angle to rotation matrices.
    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.
    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).
    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and
    # `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as axis/angle to quaternions.
    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.
    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    quaternions = torch.cat(
        [torch.cos(half_angles), axis_angle * sin_half_angles_over_angles],
        dim=-1,  # noqa E501
    )
    return quaternions


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to axis/angle.
    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
    Returns:
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.
    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor`
            # and `int`.
            torch.stack(
                [q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1
            ),  # noqa E501
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor`
            # and `int`.
            torch.stack(
                [m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1
            ),  # noqa E501
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor`
            # and `int`.
            torch.stack(
                [m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1
            ),  # noqa E501
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor`
            # and `int`.
            torch.stack(
                [m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1
            ),  # noqa E501
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is
    # small, the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to
    # a sign), forall i; we pick the best-conditioned one (with the largest
    # denominator)
    return quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to axis/angle.
    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).
    Returns:
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    return quaternions[..., 1:] / sin_half_angles_over_angles




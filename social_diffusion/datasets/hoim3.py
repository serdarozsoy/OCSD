import logging
import os
from multiprocessing.dummy import Pool as ThreadPool
from os.path import join
from time import time
from typing import List

import numpy as np

from social_diffusion import HOIM3_STATS_FILE, get_hoim3_dir
from social_diffusion.datasets.dataset import get_LocalMultiPersonDataset
from social_diffusion.sequence import MultiPersonSequence
from social_diffusion.skeleton import Skeleton

logger = logging.getLogger(__name__)

HOIM3_SKELETON = Skeleton(
    normalizing_left_jid=1,
    normalizing_right_jid=2,
    n_joints=24,
    skeleton=[
        (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7),
        (5, 8), (6, 9), (7, 10), (8, 11), (9, 12), (12, 13),
        (12, 14), (12, 15), (13, 16), (14, 17), (16, 18),
        (17, 19), (18, 20), (19, 21), (20, 22), (21, 23),
    ],
    left_jids=[1, 4, 7, 13, 16, 18, 20, 22],
    right_jids=[2, 5, 8, 14, 17, 19, 21, 23],
    leg_joints=[1, 2, 4, 5, 7, 8],
)

# Test split: every fifth living room sequence (20%), as in HUMOF.
LIVINGROOM_TEST_SCENES = [
    "livingroom_data01", "livingroom_data06", "livingroom_data11",
    "livingroom_data16", "livingroom_data21", "livingroom_data26",
    "livingroom_data31", "livingroom_data36", "livingroom_data41",
    "livingroom_data48",
]

DOWNSAMPLE = 2            # 60 fps -> 30 fps
AXIS_ORDER = [2, 1, 0]    # coordinate axes are stored in reverse order
NO_FRAME = 999999         # frame number of invalid object entries

AFFORDANCE_TYPES = [
    "sittable",         # 0
    "layable",          # 1
    "carriable",        # 2
    "pushable",         # 3
    "openable",         # 4
    "support_surface",  # 5
    "storage",          # 6
    "operable_device",  # 7
    "hand_tool",        # 8
    "exercise",         # 9
    "food_or_drink",    # 10
    "play_object",      # 11
]

OBJECT_AFFORDANCES = {
    "airhumidifier": ["carriable", "pushable", "openable", "operable_device"],
    "ashbucket": ["carriable", "pushable", "storage"],
    "banana": ["carriable", "food_or_drink", "play_object"],
    "barbell": ["carriable", "hand_tool", "exercise", "pushable"],
    "baseballbat": ["carriable", "hand_tool", "play_object", "exercise"],
    "basketball": ["carriable", "exercise", "play_object"],
    "bed": ["sittable", "layable", "pushable", "support_surface"],
    "bedside_cupboard": ["pushable", "openable", "support_surface", "storage"],
    "bedtable": ["pushable", "support_surface"],
    "bigsofa": ["sittable", "layable", "pushable", "support_surface"],
    "blanket": ["carriable", "layable", "support_surface"],
    "book": ["carriable", "play_object"],
    "bookshelf": ["pushable", "support_surface", "storage"],
    "box": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "broom": ["carriable", "hand_tool"],
    "bucket": ["carriable", "pushable", "storage"],
    "cabinet": ["pushable", "openable", "support_surface", "storage"],
    "calculator": ["carriable", "operable_device"],
    "coathanger": ["carriable", "hand_tool", "storage"],
    "coffeemachine": ["carriable", "pushable", "openable", "operable_device", "support_surface"],
    "copier": ["pushable", "openable", "operable_device", "support_surface"],
    "cuptable": ["pushable", "support_surface"],
    "cushion": ["sittable", "layable", "carriable", "support_surface"],
    "cutlery_tray": ["carriable", "support_surface", "storage"],
    "desktophost": ["carriable", "pushable", "operable_device", "support_surface"],
    "displayer": ["carriable", "pushable", "operable_device"],
    "durian": ["carriable", "food_or_drink", "play_object"],
    "electriccooker": ["carriable", "pushable", "openable", "operable_device", "support_surface"],
    "fan": ["carriable", "pushable", "operable_device"],
    "filebox": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "floorfan": ["pushable", "operable_device"],
    "floorlamp": ["pushable", "operable_device"],
    "foamroller": ["carriable", "support_surface", "exercise", "play_object"],
    "football": ["carriable", "exercise", "play_object"],
    "footstool": ["sittable", "carriable", "pushable", "support_surface"],
    "greychair": ["sittable", "carriable", "pushable", "support_surface"],
    "honeydewmelon": ["carriable", "food_or_drink", "play_object"],
    "juiceextractor": ["carriable", "pushable", "openable", "operable_device", "support_surface"],
    "keyboard": ["carriable", "operable_device"],
    "lamp1": ["carriable", "pushable", "operable_device"],
    "lamp2": ["carriable", "pushable", "operable_device"],
    "laptop": ["carriable", "operable_device"],
    "large_storage_box": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "largestoragebox": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "largetrashcan": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "longtable": ["pushable", "support_surface"],
    "massagegun": ["carriable", "hand_tool", "exercise"],
    "microwaveoven": ["carriable", "pushable", "openable", "operable_device", "support_surface", "storage"],
    "multilayerstoragebox": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "napkinbox": ["carriable", "openable", "support_surface", "storage"],
    "officechair": ["sittable", "carriable", "pushable", "support_surface"],
    "officedesk": ["pushable", "openable", "support_surface", "storage"],
    "pan": ["carriable", "hand_tool", "food_or_drink", "support_surface"],
    "pineapple": ["carriable", "food_or_drink", "play_object"],
    "pinkkettlebell": ["carriable", "hand_tool", "exercise"],
    "portablebucket": ["carriable", "pushable", "storage"],
    "projector": ["carriable", "pushable", "operable_device"],
    "purpledumbbell": ["carriable", "hand_tool", "exercise"],
    "radio": ["carriable", "pushable", "operable_device"],
    "refrigerator": ["pushable", "openable", "operable_device", "support_surface", "storage"],
    "shredder": ["pushable", "openable", "operable_device", "storage"],
    "sidetable": ["pushable", "support_surface"],
    "singletable": ["pushable", "support_surface"],
    "smallsofa": ["sittable", "layable", "pushable", "support_surface"],
    "steamer": ["carriable", "pushable", "openable", "operable_device", "support_surface", "food_or_drink"],
    "stretchingshelf": ["pushable", "support_surface", "storage"],
    "suitcase": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "talltable": ["pushable", "support_surface"],
    "teapot": ["carriable", "hand_tool", "food_or_drink", "openable", "storage"],
    "television": ["carriable", "pushable", "operable_device"],
    "tennisracket": ["carriable", "hand_tool", "exercise", "play_object"],
    "thermosflask": ["carriable", "food_or_drink", "openable", "storage"],
    "toolkit": ["carriable", "openable", "storage", "hand_tool"],
    "toycar": ["carriable", "pushable", "play_object"],
    "trashcan": ["carriable", "pushable", "openable", "support_surface", "storage"],
    "vase": ["carriable", "openable", "support_surface", "storage"],
    "volleyball": ["carriable", "exercise", "play_object"],
    "watermelon": ["carriable", "food_or_drink", "play_object"],
    "weighingscale": ["pushable", "support_surface", "operable_device"],
    "woodenchair": ["sittable", "carriable", "pushable", "support_surface"],
    "workoutbench": ["sittable", "layable", "pushable", "support_surface", "exercise"],
    "yellowchair": ["sittable", "carriable", "pushable", "support_surface"],
    "yogablock": ["carriable", "support_surface", "exercise", "play_object"],
    "yogamat": ["carriable", "sittable", "layable", "support_surface", "exercise"],
}


def affordance_vector(object_name: str) -> np.ndarray:
    """12-dim 0/1 vector over AFFORDANCE_TYPES; all zeros for unknown objects."""
    key = str(object_name).lower().replace(" ", "").replace("-", "").replace("_", "")
    vec = np.zeros(len(AFFORDANCE_TYPES), dtype=np.float32)
    for affordance in OBJECT_AFFORDANCES.get(key, []):
        vec[AFFORDANCE_TYPES.index(affordance)] = 1.0
    return vec


def _load_poses(fname: str):
    """
    :return: poses3d (n_frames, n_person, 24, 3) at 60 fps, ordered by frame,
             and the sorted frame numbers (n_frames,)
    """
    data = np.load(fname)
    poses3d = data["poses3d"].astype(np.float32)
    frame_numbers = data["frame_numbers"].astype(np.int64)
    if poses3d.ndim == 3:  # single person
        poses3d = poses3d[:, None]
    full = np.zeros((int(frame_numbers.max()) + 1,) + poses3d.shape[1:], dtype=np.float32)
    full[frame_numbers] = poses3d
    frames = np.unique(frame_numbers)
    return full[frames], frames


def _align_object(vertices: np.ndarray, object_frames: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """
    Bring one object track onto the frames of the persons.

    :param vertices: (n, 8, 3)
    :param object_frames: (n,) frame number of every entry
    :param frames: (n_frames,) sorted frame numbers of the persons
    :return: (n_frames, 8, 3). Frames without an entry take the previous one;
        frames before the first / after the last entry take the first / last one.
    """
    valid = object_frames != NO_FRAME
    vertices, object_frames = vertices[valid], object_frames[valid]
    order = np.argsort(object_frames, kind="stable")
    vertices, object_frames = vertices[order], object_frames[order]
    idx = np.searchsorted(object_frames, frames, side="right") - 1
    return vertices[np.clip(idx, 0, len(vertices) - 1)]


def _load_objects(fname: str, frames: np.ndarray):
    """
    :return: vertices (n_frames, n_objects, 8, 3) at 60 fps and the object names
    """
    data = np.load(fname)
    names, tracks = [], []
    for name in data.files:
        if name.endswith("_frame_numbers"):
            continue
        vertices = data[name]
        if vertices.ndim != 3 or vertices.shape[1:] != (8, 3):
            continue
        if f"{name}_frame_numbers" not in data.files:
            raise ValueError(f"{fname}: object '{name}' has no '{name}_frame_numbers' entry")
        names.append(name)
        tracks.append(_align_object(vertices, data[f"{name}_frame_numbers"].astype(np.int64), frames))
    if not names:
        raise ValueError(f"{fname}: no objects found")
    return np.stack(tracks, axis=1), names


def list_sequences(split: str) -> List[str]:
    """Names of the living room sequences of `split` ("train" or "test")."""
    poses_dir = join(get_hoim3_dir(), "poses")
    if not os.path.isdir(poses_dir):
        raise ValueError(
            f"HOI-M3 poses not found at {poses_dir}. Pass --hoim3_dir or set HOIM3_DATA_DIR."
        )
    suffix = "_human_joints.npz"
    available = sorted(
        f[: -len(suffix)] for f in os.listdir(poses_dir)
        if f.startswith("livingroom_") and f.endswith(suffix)
    )
    if split == "test":
        missing = [name for name in LIVINGROOM_TEST_SCENES if name not in available]
        if missing:
            raise ValueError(f"Test sequences missing in {poses_dir}: {missing}")
        return list(LIVINGROOM_TEST_SCENES)
    if split == "train":
        return [name for name in available if name not in LIVINGROOM_TEST_SCENES]
    raise ValueError(f"Unknown split '{split}', expected 'train' or 'test'")


class Hoim3Scene:
    """One HOI-M3 sequence at 30 fps."""

    @staticmethod
    def skeleton() -> Skeleton:
        return HOIM3_SKELETON

    @staticmethod
    def load(names: List[str]):
        if not names:
            return []
        with ThreadPool(min(len(names), 8)) as pool:
            return pool.map(Hoim3Scene, names)

    @staticmethod
    def load_train():
        return Hoim3Scene.load(list_sequences("train"))

    @staticmethod
    def load_test():
        return Hoim3Scene.load(list_sequences("test"))

    def __init__(self, scene_name: str):
        data_location = get_hoim3_dir()
        self.scene_name = scene_name

        poses3d, frames = _load_poses(join(data_location, "poses", f"{scene_name}_human_joints.npz"))
        vertices, self.object_names = _load_objects(
            join(data_location, "objects", f"{scene_name}_objects.npz"), frames
        )

        poses3d = poses3d[::DOWNSAMPLE][..., AXIS_ORDER]
        vertices = vertices[::DOWNSAMPLE][..., AXIS_ORDER]

        n_frames, n_person = poses3d.shape[:2]
        n_objects = vertices.shape[1]
        # (n_frames, n_person, 72)
        self.poses = poses3d.reshape(n_frames, n_person, -1)
        # (n_frames, n_objects, 36): 8 vertices (24) + affordances (12)
        affordances = np.stack([affordance_vector(name) for name in self.object_names])
        self.objects = np.concatenate(
            [
                vertices.reshape(n_frames, n_objects, 8 * 3).astype(np.float32),
                np.broadcast_to(affordances, (n_frames, n_objects, affordances.shape[1])),
            ],
            axis=-1,
        ).astype(np.float32)
        self.n_frames = n_frames
        logger.info(f"{scene_name}: {n_frames} frames, {n_person} persons, {n_objects} objects")

    def __len__(self):
        return self.n_frames

    def to_sequence(self) -> MultiPersonSequence:
        seq = MultiPersonSequence(Seq=self.poses, skel=HOIM3_SKELETON, Object=self.objects)
        seq.name = self.scene_name
        return seq


def get_hoim3_train_sequences() -> List[MultiPersonSequence]:
    _start = time()
    sequences = [scene.to_sequence() for scene in Hoim3Scene.load_train()]
    logger.info("get_hoim3_train_sequences => elapsed :%0.4f" % (time() - _start))
    return sequences


def get_hoim3_test_sequences() -> List[MultiPersonSequence]:
    _start = time()
    sequences = [scene.to_sequence() for scene in Hoim3Scene.load_test()]
    logger.info("get_hoim3_test_sequences => elapsed :%0.4f" % (time() - _start))
    return sequences


def get_hoim3_local_dataset(n_frames: int, n_in: int, sequences: List[MultiPersonSequence] = None):
    """
    :param sequences: sequences to draw clips from (default: the training split).
        For inference any sequence list works, as the dataset is then only used
        for the pose transforms and the standardization.
    """
    if sequences is None:
        sequences = get_hoim3_train_sequences()
    ds = get_LocalMultiPersonDataset(sequences, n_frames=n_frames, stats_path=HOIM3_STATS_FILE)
    ds_test = 0
    return ds, ds_test, ds.skel

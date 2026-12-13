
import numpy as np
import torch
from social_diffusion import get_hik_dir, get_static_objects_path
from social_diffusion.skeleton import Skeleton
from social_diffusion.sequence import MultiPersonSequence
from hik.data.scene import Scene
import logging
from social_diffusion.datasets.dataset import get_LocalMultiPersonDataset
from typing import List
from time import time
import os
from multiprocessing.dummy import Pool as ThreadPool


KITCHEN_SKELETON = Skeleton(
    normalizing_left_jid=1,
    normalizing_right_jid=2,
    n_joints=29,
    skeleton=[
                (0, 1),
                (0, 2),
                (1, 4),
                (4, 7),
                (7, 10),
                (2, 5),
                (5, 8),
                (8, 11),
                (16, 18),
                (18, 20),
                (17, 19),
                (19, 21),
                (13, 16),
                (14, 17),
                (12, 13),
                (12, 12),
                (12, 15),
                (15, 23),
                (24, 25),
                (24, 26),
                (25, 27),
                (26, 28),
    ],
    left_jids=[13, 16, 18, 20, 1, 4, 7, 10, 28, 26],
    right_jids=[14, 17, 19, 21, 2, 5, 8, 11, 27, 25],
    leg_joints=[4, 5, 7, 8],
)


logger = logging.getLogger(__name__)


def get_kitchen_local_dataset(n_frames: int, n_in: int):
    train_seq = get_kitchen_train_sequences() # get_kitchen_test_sequences() #
    #test_seq = get_kitchen_test_sequences()
    ds = get_LocalMultiPersonDataset(  
        train_seq,
        n_frames=n_frames)
    ds_test = 0
    return ds, ds_test, ds.skel


def get_kitchen_test_sequences(to_sequence=True) -> List[MultiPersonSequence]:
    """ """
    _start = time()
    TEST = KitchenScene.load_test()
    logger.info(
        "get_haggling_test_sequences => elapsed :%0.4f" % (time() - _start)
    )  
    if to_sequence:
        return [scene.to_sequence() for scene in TEST]
    else:
        return [scene for scene in TEST]


def get_kitchen_train_sequences(to_sequence=True) -> List[MultiPersonSequence]:
    """ """
    _start = time()
    TRAIN = KitchenScene.load_train()
    logger.info(
        "get_haggling_train_sequences => elapsed :%0.4f" % (time() - _start)
    )  
    if to_sequence:
        return [scene.to_sequence() for scene in TRAIN]
    else:
        return [scene for scene in TRAIN]
    

class KitchenScene:
    @staticmethod
    def skeleton() -> Skeleton:
        return KITCHEN_SKELETON


    @staticmethod
    def load_train():
        TRAIN_FILES = ["A", "B", "C"]
        with ThreadPool(len(TRAIN_FILES)) as p:
            return p.map(lambda name: KitchenScene(name), TRAIN_FILES)

    @staticmethod
    def load_test():
        Scenes = []
        for scene_name in ["D"]:
                scene = KitchenScene(scene_name)
                Scenes.append(scene)
        return Scenes

    def __init__(self, scene_name: str):
        data_location = get_hik_dir()
        # Construct full paths based on hik_location
        poses_path = os.path.join(data_location, "poses")
        scenes_path = os.path.join(data_location, "scenes")
        body_models_path = os.path.join(data_location, "body_models")

        dataset_name = scene_name 
        scene = Scene.load_from_paths(
            dataset_name,
            poses_path,
            scenes_path,
            body_models_path,
        )

        # (129722, 18, 29, 3)
        data = scene.poses3d[scene.frames]
        t,  p , j , d = data.shape
        data = data.reshape(t, p, j * d)
          # shape (b, t, p, j, d)
        self.poses = data


        self.objects = np.load(get_static_objects_path(scene_name))
        self.n_frames = len(self.poses)
        # create list of pids from 0 to 15
        # self.pids = list(range(16))
        #input_masks = data['input_masks']  
        print("input shape", self.poses.shape)
        print("length", len(self.poses))
        

    def __len__(self):
        return self.n_frames

    def to_sequence(self) -> MultiPersonSequence:
        return MultiPersonSequence(
            Seq=self.get_poses(), skel=KitchenScene.skeleton(), Object=self.objects
        )  # noqa E501


    def get_poses(self, sigma=0.5):
        return self.poses
import hashlib
from multiprocessing.pool import ThreadPool
from einops import rearrange, reduce
from typing import List
import numpy as np
import numba as nb
from social_diffusion import WeirdShapeError
from social_diffusion.skeleton import Skeleton


class Sequence:
    def __init__(self, n_frames):
        self.n_frames = n_frames

    def get_uid(self) -> str:
        raise NotImplementedError()

    def __len__(self):
        return self.n_frames


def get_uid(seq):
    return seq.get_uid()


class MultiPersonSequence(Sequence):
    """
    Represents an entire continous sequence of potentially multiple persons
    A mask defines if a person is visible (1) or not (0)
    """

    @staticmethod
    def global_uid(sequences: List):
        with ThreadPool(processes=len(sequences)) as p:
            return (
                "Gmps_"
                + hashlib.sha1(  # noqa B324
                    "___".join(p.map(get_uid, sequences)).encode("utf-8")
                ).hexdigest()
            )

    def __init__(
        self, Seq: np.ndarray, skel: Skeleton, Mask: np.ndarray = None, Object: np.ndarray = None
    ):  # noqa E501
        """
        :param Seq: {n_frames x n_person x jd}
        :param Mask: {n_frames x n_person} in {0, 1}
        """
        self.__uid = None
        self.n_frames = Seq.shape[0]
        self.n_person = Seq.shape[1]
        if Mask is None:
            Mask = np.ones((self.n_frames, self.n_person), dtype=np.float32)
        else:
            if (
                len(Mask.shape) != 2
                or Mask.shape[0] != self.n_frames
                or Mask.shape[1] != self.n_person
            ):
                raise WeirdShapeError(f"weird mask shape: {Mask.shape}")

        if len(Seq.shape) == 4:
            if Mask.shape[3] != 3:
                raise WeirdShapeError(f"(1) weird sequence shape: {Seq.shape}")
            if Seq.shape[2] != skel.n_joints:
                raise WeirdShapeError(
                    f"(1) Seq shape ({Seq.shape}) and Skeleton (j={skel.n_joints}) do not fit"  # noqa E501
                )
            Seq = rearrange("t p j d -> t p (j d)")
        if len(Seq.shape) != 3:
            raise WeirdShapeError(f"(2) weird sequence shape: {Seq.shape}")
        if Seq.shape[2] != 3 * skel.n_joints:
            f"(2) Seq shape ({Seq.shape}) and Skeleton (j={skel.n_joints}) do not fit"  # noqa E501

        super().__init__(n_frames=self.n_frames)

        self.skel = skel

        if Seq.dtype != np.float32:
            Seq = Seq.astype(np.float32)
        if Mask.dtype != np.float32:
            Mask = Mask.astype(np.float32)
        self.Seq = Seq * rearrange(Mask, "t p -> t p 1")
        self.Mask = Mask
        self.Object = Object

    def flip_lr(self):
        """
        flips left-right jids
        """
        Seq_new = self.Seq.copy()
        Mask_new = self.Mask.copy()
        skel = self.skel
        for pid in range(self.n_person):
            Seq_new[:, pid] = skel.flip_lr(Seq_new[:, pid])
        return MultiPersonSequence(Seq=Seq_new, Mask=Mask_new, skel=skel)


    def is_masked(self):
        """
        :returns True iff at least one frame has a masked pose
        """
        return np.min(self.Mask) < 0.9

    def n_max_person(self):
        return self.n_person

    def drop_empty_rows(self):
        M = (reduce(self.Mask, "t p -> p", "sum") > 0.5).nonzero()[0]
        if len(M) > 0 and len(M) < self.n_max_person():
            Seq = np.ascontiguousarray(self.Seq[:, M])
            Mask = np.ascontiguousarray(self.Mask[:, M])
            return MultiPersonSequence(Seq=Seq, skel=self.skel, Mask=Mask)
        else:
            return self

    def split_into_sequences_with_equal_n_person(self):
        """
        slits the sequence into subsquences with equal number of
        person each
        """
        all_sequences = []
        last_start = 0
        for t in range(1, self.n_frames):
            if np.sum(np.abs(self.Mask[t] - self.Mask[t - 1])) > 0.01:
                cur_Seq = self.Seq[last_start:t].copy()
                cur_Mask = self.Mask[last_start:t].copy()
                all_sequences.append(
                    MultiPersonSequence(
                        Seq=cur_Seq, Mask=cur_Mask, skel=self.skel
                    ).drop_empty_rows()
                )
                last_start = t
        # handle the last entry
        cur_Seq = self.Seq[last_start : t + 1].copy()  # noqa E501
        cur_Mask = self.Mask[last_start : t + 1].copy()  # noqa E501
        all_sequences.append(
            MultiPersonSequence(
                Seq=cur_Seq, Mask=cur_Mask, skel=self.skel
            ).drop_empty_rows()
        )
        return all_sequences

    def __getitem__(self, index):
        # return the appropriate item
        return self.Seq[index]


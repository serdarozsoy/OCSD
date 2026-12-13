import logging
import math as m
import random
from tqdm import tqdm
import social_diffusion.transforms.transforms as T
from social_diffusion import WeirdShapeError, STATS_FILE
from social_diffusion.sequence import MultiPersonSequence
from social_diffusion.datasets import calculate_standardization
from social_diffusion.skeleton import LocalSkeleton
from torch.utils.data import Dataset
from typing import List, Tuple
import numpy as np
from einops import rearrange
import torch
import os


logger = logging.getLogger(__name__)


### NEW ###
def dynamic_person_collate(batch: List[dict]) -> dict:
    """
    Custom collate function to handle a dynamic number of persons per sample.
    This function finds the maximum number of people in the current batch
    and pads all samples to that size.

    Args:
        batch: A list of dictionaries, where each dict is an output from __getitem__.
               Example: [{'X_0': (t, p1, d), 'mask': (t, p1)}, {'X_0': (t, p2, d), ...}]

    Returns:
        A single dictionary containing batched and padded tensors.
    """
    # Find the maximum number of persons in this batch
    max_persons = 0
    if batch:
        max_persons = max(item['X_0'].shape[1] for item in batch)

    # If the batch is empty or no persons are in any sample, handle gracefully
    if max_persons == 0:
        if not batch:
            return {}
        # Get shape info from the first item
        b_size = len(batch)
        t, _, d = batch[0]['X_0'].shape
        # Return correctly shaped empty tensors
        return {
            "X_0": torch.empty(b_size, t, 0, d, dtype=torch.float32),
            "mask": torch.empty(b_size, t, 0, dtype=torch.uint8)
        }

    batch_X_0_list = []
    batch_mask_list = []

    for item in batch:
        # Convert numpy arrays from dataset to PyTorch tensors
        X_0 = torch.from_numpy(item['X_0']).float()
        mask = torch.from_numpy(item['mask']).byte()

        # Determine how much padding is needed for this specific item
        num_persons = X_0.shape[1]
        padding_needed = max_persons - num_persons

        if padding_needed > 0:
            # Get dimensions from the current item for creating padding
            t, _, d = X_0.shape

            # Create padding tensors. Pad with 0 for both data and mask.
            padding_X_0 = torch.zeros(t, padding_needed, d, dtype=X_0.dtype)
            X_0 = torch.cat([X_0, padding_X_0], dim=1) # Append padding

            padding_mask = torch.zeros(t, padding_needed, dtype=mask.dtype)
            mask = torch.cat([mask, padding_mask], dim=1) # Append padding

        batch_X_0_list.append(X_0)
        batch_mask_list.append(mask)

    # Stack all padded items into a single batch tensor
    final_X_0 = torch.stack(batch_X_0_list, dim=0)
    final_mask = torch.stack(batch_mask_list, dim=0)

    #return {"X_0": final_X_0, "mask": final_mask}
    result = {"X_0": final_X_0, "mask": final_mask}

    # --- Handle objects if present ---
    has_objects = 'objects' in batch[0]
    
    if has_objects:
        # Find the maximum number of objects in this batch
        max_objects = max(item['objects'].shape[0] for item in batch)
        
        batch_objects_list = []
        batch_object_mask_list = []
        
        for item in batch:
            # Convert numpy array to PyTorch tensor
            objects = torch.from_numpy(item['objects']).float()  # (n_obj, d_obj)
            
            num_objects = objects.shape[0]
            padding_needed = max_objects - num_objects
            
            # Create object mask: 1 for valid objects, 0 for padding
            object_mask = torch.ones(num_objects, dtype=torch.uint8)
            
            if padding_needed > 0:
                # Get feature dimension
                d_obj = objects.shape[1]
                
                # Pad objects with zeros
                padding_objects = torch.zeros(padding_needed, d_obj, dtype=objects.dtype)
                objects = torch.cat([objects, padding_objects], dim=0)  # (max_n_obj, d_obj)
                
                # Pad object mask with zeros
                padding_object_mask = torch.zeros(padding_needed, dtype=torch.uint8)
                object_mask = torch.cat([object_mask, padding_object_mask], dim=0)  # (max_n_obj,)
            
            batch_objects_list.append(objects)
            batch_object_mask_list.append(object_mask)
        
        # Stack all padded object tensors
        final_objects = torch.stack(batch_objects_list, dim=0)  # (b, max_n_obj, d_obj)
        final_object_mask = torch.stack(batch_object_mask_list, dim=0)  # (b, max_n_obj)
        
        result["objects"] = final_objects
        result["objects_mask"] = final_object_mask
    
    return result

class MultiPersonDataset(Dataset):
    def __init__(
        self,
        sequences: List[MultiPersonSequence],
        n_frames: int,
        *,
        steps_per_epoch: int = 20000, # Define number of samples per epoch
        create_batch_entry_fn=None,
        undo_batch_fn=None,
        do_standardize: bool = True,
        p_mu=None,
        p_std=None,
        skel=None,
        calculate_standardization_fn=None,
        stats_path=None,
    ):
        """
        :param stats_path: .npz with the pose standardization statistics
            (default: the HiK statistics)
        :param create_batch_entry_fn:
            fn(P: {n_frames x n_person x jd}, skel: Skeleton) -> {batch entry}
            undo_data
        :param undo_batch_fn: fn(P: {n_frames x n_person x jd}
            kel: Skeleton, undo_data)
        :param augmentation_fn: fn(Seq: n_frames x n_person x jd}
            skel: Skeleton)
        """
        super().__init__()

        self.n_frames = n_frames
        #self.ss = ss
        self.sequences = sequences

        # ### MODIFIED LOGIC ###
        # Instead of building a fixed index map, we just identify valid sequences
        # and their possible start points.
        logger.info("Setting up for dynamic sampling...")
        self.valid_sequences = []
        for i, seq in enumerate(self.sequences):
            if len(seq) >= self.n_frames:
                self.valid_sequences.append({
                    "seq_idx": i,
                    "max_start": len(seq) - self.n_frames
                })

        if not self.valid_sequences:
            raise ValueError("No sequences are long enough for the given n_frames.")
        
        # An "epoch" is now defined by a fixed number of random samples.
        self.steps_per_epoch = steps_per_epoch
        
        logger.info(f"Ready for dynamic sampling from {len(self.valid_sequences)} valid sequences.")


        self.create_batch_entry_fn = create_batch_entry_fn
        self.undo_batch_fn = undo_batch_fn

        #self.num_objects = 50 #num_objects
        self.object_points_per = 8 #object_points_per
        self.object_point_dim = 3 #object_point_dim
        self.object_categories = 12 #object_categories
        self.raw_object_features = self.object_points_per * self.object_point_dim + self.object_categories
        #logger.info(f"Expecting object structure: {self.num_objects} objects, {self.raw_object_features} features/obj.")


        if p_mu is not None and not do_standardize:
            raise ValueError("You pass standardization parameter but you have standardization deactivated.. bug?")

        self.do_standardize = do_standardize

        if skel is None:
            self.skel = sequences[0].skel
        else:
            self.skel = skel


        self.p_mu = None
        self.p_std = None

        stats_path = str(STATS_FILE if stats_path is None else stats_path)
        self.stats_path = stats_path

        # If user provided p_mu/p_std explicitly, use them (unchanged)
        if p_mu is not None:
            assert p_std is not None
            self.p_mu = p_mu.astype(np.float32)
            self.p_std = p_std.astype(np.float32)
        else:
            # If stats_path provided and exists -> load and use
            if stats_path is not None and os.path.exists(stats_path):
                try:
                    loaded = np.load(stats_path)
                    if "p_mu" in loaded and "p_std" in loaded:
                        self.p_mu = loaded["p_mu"].astype(np.float32)
                        self.p_std = loaded["p_std"].astype(np.float32)
                        logger.info(f"Loaded standardization stats from {stats_path}")
                        print(f"Loaded standardization stats from {stats_path}")
                    else:
                        logger.warning(f"{stats_path} exists but keys not found.")
                        self.p_mu = None
                        self.p_std = None
                        print(f"{stats_path} exists but keys not found.")
                        raise ValueError(f"{stats_path} exists but keys not found.")
                except Exception as e:
                    logger.warning(f"Failed to load stats file {stats_path}: {e}.")
                    print(f"Failed to load stats file {stats_path}: {e}.")
                    self.p_mu = None
                    self.p_std = None
                    raise ValueError(f"Failed to load stats file {stats_path}: {e}.")

            # mask out standardization
            standardization_mask = skel.standardization_mask  # 1 x jd
            inverse_standardization_mask = ((standardization_mask < 0.5) * 1).astype("float32")
            fixed_p_std = np.ones_like(self.p_std)
            self.p_mu = self.p_mu * standardization_mask
            self.p_std = (self.p_std * standardization_mask + fixed_p_std * inverse_standardization_mask)

        # -- ctor over --


    def __len__(self):
        # The length of the dataset is the number of steps we define for an epoch.
        return self.steps_per_epoch

    def _get_raw_segment(self, seq_idx: int, start: int):
        """
        Return raw segment slice: shape (n_frames, n_person, jd)
        The MultiPersonSequence object you've been using stores .Seq in that layout.
        """
        seq = self.sequences[seq_idx]
        seg = seq.Seq[start : start + self.n_frames]  # expect shape (t, p, jd)
        objects = seq.Object  # static objects: (num_objects, raw_object_features)
        if objects.ndim == 3:
            # objects tracked over time (HOI-M3): (n_seq_frames, num_objects, raw_object_features).
            # One state per training clip, taken at the last frame of the clip.
            ref_idx = min(start + self.n_frames - 1, len(objects) - 1)
            objects = objects[ref_idx]
        #print("objects shape", objects.shape)
        return seg, objects


    ### MODIFIED ###
    def _select_active_persons(self, raw_seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Selects only persons who are present in at least one frame of the segment.
        This removes the need for fixed padding at the dataset level.

        Args:
            raw_seg: A numpy array of shape (t, p, jd) from the original data.

        Returns:
            A tuple containing:
            - active_seg (np.ndarray): Segment with only active persons, shape (t, p_active, jd).
            - active_mask (np.ndarray): Presence mask for active persons, shape (t, p_active).
        """
        t, p, jd = raw_seg.shape

        # A person is present if the sum of absolute values of their joint data is > 0.
        # This creates a boolean mask of shape (t, p).
        presence_per_frame = (np.abs(raw_seg).sum(axis=2) > 0.0)

        # A person is "active" in the segment if they are present in at least one frame.
        # This creates a boolean mask of shape (p,).
        active_persons_mask = np.any(presence_per_frame, axis=0)

        # If no one is active in this segment, return empty tensors.
        if not np.any(active_persons_mask):
            return np.empty((t, 0, jd), dtype=raw_seg.dtype), np.empty((t, 0), dtype=np.uint8)

        # Use the boolean mask to slice the segment and keep only the columns of active persons.
        active_seg = raw_seg[:, active_persons_mask, :]

        # Also slice the presence mask to match the new person dimension.
        active_mask = presence_per_frame[:, active_persons_mask].astype(np.uint8)

        return active_seg, active_mask



    def __getitem__(self, index: int):
        # The 'index' argument is now just a trigger to fetch a new sample;
        # its specific value doesn't matter as much as in the indexed approach.

        # 1. Randomly select a valid sequence
        selected_seq_info = random.choice(self.valid_sequences)
        seq_idx = selected_seq_info["seq_idx"]
        
        # 2. Randomly select a valid starting frame within that sequence
        start = random.randint(0, selected_seq_info["max_start"])

        # 3. The rest of the logic is identical to before!
        raw_seg, objects = self._get_raw_segment(seq_idx, start)
        #print("raw_objects shape", objects.shape)
        active_seg, mask = self._select_active_persons(raw_seg)

        if self.create_batch_entry_fn:
            P, undo_data = self.create_batch_entry_fn(active_seg, self.skel)
        else:
            P = active_seg

        if self.do_standardize:
            P = self.do_standardization(P)

        return {"X_0": P.astype(np.float32), "mask": mask, "objects": objects.astype(np.float32)}



    def get_raw(self, index: int):
        return self.__data[index]


    def undo_batch_entry(self, P, undo_data=None, mask=None): # <-- ADD MASK ARGUMENT
            if self.undo_batch_fn is None:
                # Still apply mask even if there's no other operation
                if mask is not None:
                    return P * np.expand_dims(mask, axis=-1)
                return P
            else:
                # Pass the mask down to the specific undo function (e.g., from_local)
                return self.undo_batch_fn(P, self.skel, undo_data, mask=mask)


    def create_batch_entry(self, P):
        if self.create_batch_entry_fn is None:
            return P, None
        else:
            return self.create_batch_entry_fn(P, self.skel)

    def do_standardization(self, Seq):
        """
        :param Seq: {n_frames x 3 x jd}
        """
        if self.do_standardize:
            if not isinstance(Seq, np.ndarray):
                Seq = Seq.detach().cpu().numpy()
            assert Seq.shape[2] == self.skel.n_joints * 3
            p_mu = rearrange(self.p_mu, "b jd -> 1 b jd")
            p_std = rearrange(self.p_std, "b jd -> 1 b jd")
            return (Seq - p_mu) / p_std
        else:
            return Seq


    def undo_standardization(self, Seq, mask=None):
        """
        :param Seq: {n_frames x n_person x jd}
        :param mask: (Optional) {n_frames x n_person} boolean or float mask.
        """
        if self.do_standardize:
            if not isinstance(Seq, np.ndarray):
                Seq = Seq.detach().cpu().numpy()
            assert Seq.shape[2] == self.skel.n_joints * 3, "Mismatched joint dimension"
            
            p_mu = rearrange(self.p_mu, "b jd -> 1 b jd")
            p_std = rearrange(self.p_std, "b jd -> 1 b jd")
            
            # Perform the standard undo operation
            unstandardized_seq = p_mu + (Seq * p_std)
            
            # --- ADDED LOGIC ---
            # If a mask is provided, apply it to keep non-existing persons as zero.
            if mask is not None:
                # Ensure mask is broadcastable (t, p) -> (t, p, 1)
                mask = np.expand_dims(mask, axis=-1)
                return unstandardized_seq * mask
            
            return unstandardized_seq
        else:
            return Seq


    def batch_undo_standardization(self, Seq):
        """
        Keep gradients!
        :param Seq: {n_batch x n_frames x 3 x jd}
        """
        if self.do_standardize:
            p_mu = torch.from_numpy(
                rearrange(self.p_mu, "b jd -> 1 1 b jd")
            ).to(  # noqa E501
                Seq.device
            )
            p_std = torch.from_numpy(
                rearrange(self.p_std, "b jd -> 1 1 b jd")
            ).to(  # noqa E501
                Seq.device
            )
            return p_mu + (Seq * p_std)
        else:
            return Seq



def get_LocalMultiPersonDataset(
    sequences: List[MultiPersonSequence],
    n_frames: int,
    *,
    #ss: int = 10,
    p_mu=None,
    p_std=None,
    do_standardize=True, 
    use_rotpoints=True, #True,
    stats_path=None,
) -> MultiPersonDataset:
    def create_batch_entry_fn(Seq, skel):
        if len(Seq.shape) != 3:
            raise WeirdShapeError(
                f"Weird shape for normalization: {Seq.shape}"
            )  #
        n_frames = Seq.shape[0]
        n_person = Seq.shape[1]
        #print("n_person", n_person)

        Seq_norm = []
        for pid in range(n_person):
            seq = Seq[:, pid]
            seq = skel.to_local(seq, use_rotpoints=use_rotpoints, is_flat=True)
            Seq_norm.append(seq)
        Seq_norm = np.array(Seq_norm, dtype=np.float32)
        #print("after to_local", Seq_norm.shape)
        Seq_norm = rearrange(Seq_norm, "p t jd -> t p jd")
        #print("after rearrange", Seq_norm.shape)
        
        return Seq_norm, None


    # ---  UPDATED undo_batch_fn ---
    def undo_batch_fn(Seq, skel, undo_data, mask=None):
        """
        :param Seq: {n_frames x n_person x jd}
        :param undo_data: (Not used in this implementation)
        :param mask: (Optional) {n_frames x n_person} mask
        """
        if len(Seq.shape) != 3:
            raise WeirdShapeError(
                f"Weird shape for normalization: {Seq.shape}"
            )

        # Call the new, vectorized from_local_group and pass the mask
        return skel.from_local_group(Seq, mask=mask, use_rotpoints=use_rotpoints)
    calculate_standardization_fn = None

    parent_skel = sequences[0].skel
    skel = LocalSkeleton(parent_skel)

    return MultiPersonDataset(
        sequences=sequences,
        n_frames=n_frames,
        #ss=ss,
        p_mu=p_mu,
        p_std=p_std,
        do_standardize=do_standardize,
        skel=skel,
        create_batch_entry_fn=create_batch_entry_fn,
        undo_batch_fn=undo_batch_fn,
        calculate_standardization_fn=calculate_standardization_fn,
        stats_path=stats_path,
    )



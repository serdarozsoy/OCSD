import numpy as np
import math as m
from annoy import AnnoyIndex
import numpy.linalg as la
import numba as nb
from typing import List
from einops import rearrange
from tqdm import tqdm
from hik.transforms.transforms import normalize

def compress_seq(seq, relevant_jids):
    """
    :param seq: {n_frames x 56}
    """
    #print("seq.shape:", seq.shape)
    seq = rearrange(seq.copy(), "t (j d) -> t j d", j=29, d=3)
    seq = normalize(seq, frame=0, jid_left=1, jid_right=2)
    return rearrange(seq[:, relevant_jids], "t j d -> (t j d)")

class Database:
    def __init__(self, scenes: List, motion_word_size=10, ss=1):
        self.relevant_jids = [1,2,4,5,7,8,16,17,18,19,20,21]
        self.compress_fn = compress_seq
        self.motion_word_size = motion_word_size
        
        assert int(m.ceil(motion_word_size / ss)) == int(m.floor(motion_word_size / ss))
        n_dim = (len(self.relevant_jids) * 3) * motion_word_size // ss
        self.ss = ss
        self.meta = []
        self.lookup = AnnoyIndex(n_dim, "euclidean")

        for scene in tqdm(scenes):
            poses = scene #.get_poses()
            n_frames = poses.shape[0]
            n_person = poses.shape[1]
            poses = poses.reshape(n_frames, n_person, -1)
            #print("n_person:", n_person)

            for t in range(n_frames - motion_word_size):
                for i in range(n_person):
                    seq = poses[t : t + motion_word_size, i]
                    #print(f"t:{t}, i:{i}, seq.shape:{seq.shape}")
                    #print(f"seq[::ss].shape:{seq[::ss].shape}")
                    try:
                        word = self.compress_fn(seq[::ss], self.relevant_jids)
                        self.lookup.add_item(len(self.meta), word)
                        self.meta.append({
                            "pid": i,
                            "t": t,
                            #"name": scene.scene_name,
                        })
                    except:
                        seq = rearrange(seq, "t (j d) -> t j d", j=29, d=3)

        self.lookup.build(-1)

    def query(self, subseq):
        """
        :param subseq: {n_dim}
        """
        i = self.lookup.get_nns_by_vector(vector=subseq, n=1, include_distances=False)
        i = i[0]
        true_seq = self.lookup.get_item_vector(i)
        kernel_size = self.motion_word_size
        true_seq = np.reshape(true_seq, (kernel_size, -1))
        query_seq = np.reshape(subseq, (kernel_size, -1))
        dist = ndms(true_seq, query_seq, kernel_size=kernel_size)
        return dist, i

    def rolling_query(self, subseq):
        """
        :param subseq: {n_frames x dim}
        """
        subseq = subseq.astype("float64")
        kernel_size = self.motion_word_size
        assert len(subseq) > kernel_size, str(subseq.shape)
        distances = []
        identities = []
        for frame in range((len(subseq) - kernel_size) + 1):
            sub_seq = subseq[frame : frame + kernel_size].copy()
            # #if seq[::ss] is all zeros, skip
            #print(f"Processing frame: {frame}, sub_seq shape: {sub_seq.shape}")
            if np.all(sub_seq[::self.ss] == 0):
                #print(f"Skipping all-zero sequence at frame:{frame}")
                continue
            #if np.any(sub_seq[::self.ss] == 0):
            if np.any(np.isnan(sub_seq[::self.ss])):
                print (f"shape of sub_seq[::self.ss]: {sub_seq[::self.ss].shape}")
                #print(f"Skipping any-zero sequence at frame:{sub_seq[::self.ss]}")
                print(f"Skipping any-zero sequence at frame:{frame}")
                continue
            word = self.compress_fn(sub_seq[::self.ss], self.relevant_jids)
            word = word.flatten()
            d, i = self.query(word)
            distances.append(d)
            identities.append(i)
        distances = np.array(distances)
        return distances, identities

    def __len__(self):
        return self.lookup.get_n_items()

@nb.njit(nb.float64[:, :](nb.float64[:, :]), nogil=True)
def velocity(seq):
    """
    :param [n_frames x dim]
    """
    n_frames = len(seq)
    dim = seq.shape[1]
    V = np.empty((n_frames - 1, dim), dtype=np.float64)
    for t in range(n_frames - 1):
        V[t] = seq[t + 1] - seq[t]
    return V

@nb.njit(nb.float64(nb.float64[:, :], nb.float64[:, :], nb.int64), nogil=True)
def ndms(true_seq, query_seq, kernel_size):
    """
    :param true_seq: [kernel_size x n_useful_joints*3]
    :param query_seq: [kernel_size x n_useful_joints*3]
    """
    eps = 0.0000001
    true_v_ = np.ascontiguousarray(velocity(true_seq))
    query_v_ = np.ascontiguousarray(velocity(query_seq))
    dim = true_v_.shape[1]
    n_features = dim // 3
    true_v = true_v_.reshape((kernel_size - 1, n_features, 3))
    query_v = query_v_.reshape((kernel_size - 1, n_features, 3))
    total_score = 0.0
    for t in range(kernel_size - 1):
        for jid in range(n_features):
            a = np.expand_dims(true_v[t, jid], axis=0)
            b_T = np.expand_dims(query_v[t, jid], axis=1)
            norm_a = max(la.norm(a), eps)
            norm_b = max(la.norm(b_T), eps)
            cos_sim = (a @ b_T) / (norm_a * norm_b)
            disp = min(norm_a, norm_b) / max(norm_a, norm_b)
            score = ((cos_sim + 1) * disp) / 2.0
            total_score += score[0, 0] / n_features
    return total_score / (kernel_size - 1)
import math
import torch
import torch.nn as nn
from social_diffusion.transforms.rotation import tn_rot3d_c
from social_diffusion.diffusion import DiffusionModel
from social_diffusion.skeleton import Skeleton

from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange

SETTINGS = ("hik_2s", "hik_10s", "hoim3_2s")


# --------------------------
# Object modules (unchanged)
# --------------------------
class ObjTokenEncoder(nn.Module):
    def __init__(self, in_dim, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
    def forward(self, x):  # x: (B,T,P,M,Fin) or (B,P,M,Fin)
        y = self.norm(x)
        y = self.mlp(y)
        return y  # (..., d_model)

class ObjXAttnFiLM(nn.Module):
    def __init__(self, d_h, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_h, n_heads, batch_first=True)
        self.to_gamma_beta = nn.Linear(d_h, 2 * d_h)

    def forward(self, H, O, obj_mask=None):
        """
        H: (B,T,P,d)   person features at this scale (queries)
        O: (B,T,P,M,d) object tokens already projected to d
        obj_mask: (B,T,P,M) boolean; True = valid token
        """
        B, T, P, d = H.shape
        M = O.size(3)
        Hf = H.reshape(B * T * P, 1, d)      # queries
        Of = O.reshape(B * T * P, M, d)      # keys/values

        if obj_mask is None:
            # no masking → run attention on all rows
            A, _ = self.attn(Hf, Of, Of, key_padding_mask=None)
            Af = A
        else:
            key_padding = (~obj_mask.bool()).reshape(B * T * P, M)  # True=pad
            # rows with at least one unmasked key
            valid_rows = (~key_padding).any(dim=1)                  # (BTP,)
            Af = torch.zeros_like(Hf)

            if valid_rows.any():
                idx = valid_rows.nonzero(as_tuple=False).squeeze(1)
                H_sel = Hf.index_select(0, idx)
                O_sel = Of.index_select(0, idx)
                kp_sel = key_padding.index_select(0, idx)

                A_sel, _ = self.attn(H_sel, O_sel, O_sel, key_padding_mask=kp_sel)
                Af.index_copy_(0, idx, A_sel)
            # rows with all keys masked keep Af=0 (no attention contribution)

        A = Af.reshape(B, T, P, d)
        gb = self.to_gamma_beta(A)           # (B,T,P,2d)
        gamma, beta = gb.chunk(2, dim=-1)
        return H * (1 + gamma) + beta


# --------------------------
# NEW: Social Pooling Modules
# --------------------------
class SocialAttentionPooling(nn.Module):
    """Attention-based pooling over social neighbors."""
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        """
        x: (B, P, D, T) - features from all persons
        mask: (B, P) - boolean, True = valid person
        Returns: (B, D, T) - aggregated social context
        """
        B, P, D, T = x.shape
        
        # Rearrange to (B*T, P, D) for attention
        x_flat = rearrange(x, "b p d t -> (b t) p d")
        
        # Expand query to batch size
        query = self.query.expand(B * T, 1, D)
        
        # Create key padding mask if provided
        key_padding_mask = None
        if mask is not None:
            # mask: (B, P) -> (B*T, P)
            key_padding_mask = (~mask.bool()).unsqueeze(1).expand(B, T, P)
            key_padding_mask = rearrange(key_padding_mask, "b t p -> (b t) p")
        
        # Apply attention
        attn_out, _ = self.attn(query, x_flat, x_flat, key_padding_mask=key_padding_mask)
        attn_out = self.norm(attn_out.squeeze(1))  # (B*T, D)
        
        # Reshape back
        return rearrange(attn_out, "(b t) d -> b d t", b=B, t=T)


class SocialMaxPooling(nn.Module):
    """Max pooling over social neighbors with masking."""
    def __init__(self):
        super().__init__()
        
    def forward(self, x, mask=None):
        """
        x: (B, P, D, T) - features from all persons
        mask: (B, P) - boolean, True = valid person
        Returns: (B, D, T) - aggregated social context
        """
        B, P, D, T = x.shape
        
        if mask is not None:
            # Expand mask to match x dimensions: (B, P) -> (B, P, D, T)
            mask_expanded = mask.float().unsqueeze(-1).unsqueeze(-1)  # (B, P, 1, 1)
            # Replace invalid entries with very negative value for max
            x_masked = x * mask_expanded + (1 - mask_expanded) * (-1e9)
        else:
            x_masked = x
        
        # Max pool over person dimension
        pooled, _ = x_masked.max(dim=1)  # (B, D, T)
        return pooled


class SocialTopKPooling(nn.Module):
    """Top-K neighbor selection based on learned importance scores."""
    def __init__(self, d_model, k=3, aggregation="mean"):
        """
        Args:
            d_model: feature dimension
            k: number of top neighbors to keep
            aggregation: how to aggregate top-k ("mean", "max", "attention")
        """
        super().__init__()
        self.k = k
        self.aggregation = aggregation
        
        # Learnable importance scorer
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        
        if aggregation == "attention":
            self.attn_pool = SocialAttentionPooling(d_model, n_heads=4)
    
    def forward(self, x, mask=None):
        """
        x: (B, P, D, T) - features from all persons
        mask: (B, P) - boolean, True = valid person
        Returns: (B, D, T) - aggregated social context
        """
        B, P, D, T = x.shape
        
        # Compute importance scores: average over time, then score
        x_avg = x.mean(dim=-1)  # (B, P, D)
        scores = self.scorer(x_avg).squeeze(-1)  # (B, P)
        
        # Apply mask to scores
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), float('-inf'))
        
        # Get top-k indices
        k = min(self.k, P)
        _, topk_indices = scores.topk(k, dim=1)  # (B, k)
        
        # Create selection mask
        topk_mask = torch.zeros(B, P, device=x.device, dtype=torch.bool)
        topk_mask.scatter_(1, topk_indices, True)
        
        # Combine with original mask
        if mask is not None:
            topk_mask = topk_mask & mask.bool()
        
        if self.aggregation == "mean":
            # Masked mean over top-k
            mask_expanded = topk_mask.float().unsqueeze(-1).unsqueeze(-1)  # (B, P, 1, 1)
            x_masked = x * mask_expanded
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            return x_masked.sum(dim=1) / denom
            
        elif self.aggregation == "max":
            mask_expanded = topk_mask.float().unsqueeze(-1).unsqueeze(-1)
            x_masked = x * mask_expanded + (1 - mask_expanded) * (-1e9)
            pooled, _ = x_masked.max(dim=1)
            return pooled
            
        elif self.aggregation == "attention":
            return self.attn_pool(x, topk_mask)
        
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")


class SocialMeanPooling(nn.Module):
    """Mean pooling over social neighbors (original behavior, wrapped as module)."""
    def __init__(self):
        super().__init__()
        
    def forward(self, x, mask=None):
        """
        x: (B, P, D, T) - features from all persons
        mask: (B, P) - boolean, True = valid person
        Returns: (B, D, T) - aggregated social context
        """
        B, P, D, T = x.shape
        
        if mask is not None:
            mask_expanded = mask.float().unsqueeze(-1).unsqueeze(-1)  # (B, P, 1, 1)
            x_masked = x * mask_expanded
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            return x_masked.sum(dim=1) / denom
        else:
            return x.mean(dim=1)


# --------------------------
# Backbone (unchanged)
# --------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class TemporalConv1d(nn.Module):
    """
    long_term=False (2 s model): zero padding of k-1, then the last k-stride frames are chomped.
    long_term=True (10 s model): replicate padding; stride 1 is centred (optionally dilated,
    no chomp); stride > 1 pads k-1 and chomps as above.
    """
    def __init__(self, dim_in, dim_out, kernel_size, stride, dilation=1, long_term=False):
        super().__init__()
        assert long_term or dilation == 1, "dilation is only used by the long-term (10 s) model"
        self.centered = long_term and stride == 1
        padding = (kernel_size - 1) * dilation // 2 if self.centered else (kernel_size - 1)
        self.conv = nn.Conv1d(
            dim_in, dim_out, kernel_size=kernel_size,
            padding=padding, stride=stride, dilation=dilation,
            padding_mode="replicate" if long_term else "zeros",
        )
        self.stride = stride
        self.kernel_size = kernel_size
    def forward(self, x):  # x: (B, C, T)
        if self.centered:
            return self.conv(x)
        chomp = self.kernel_size - self.stride
        return self.conv(x)[:, :, :-chomp].contiguous()


class ResidualBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, time_dim: int = -1, long_term: bool = False):
        super().__init__()
        self.time_dim = time_dim
        self.proj = nn.Identity() if dim_in == dim_out else nn.Conv1d(dim_in, dim_out, 1)
        if self.time_dim > 0:
            self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim_out * 2))
        dil1, dil2 = (2, 4) if long_term else (1, 1)
        self.net = nn.Sequential(
            TemporalConv1d(dim_in=dim_in, dim_out=dim_out, kernel_size=3, stride=1,
                           dilation=dil1, long_term=long_term),
            nn.SiLU(),
            Rearrange("b d t -> b t d"),
            nn.LayerNorm(dim_out),
            Rearrange("b t d -> b d t"),
            TemporalConv1d(dim_in=dim_out, dim_out=dim_out, kernel_size=3, stride=1,
                           dilation=dil2, long_term=long_term),
        )
    def forward(self, x, time_emb=None):
        out = self.net(x)
        if self.time_dim > 0:
            time_scale, time_shift = self.mlp(time_emb).chunk(2, dim=1)
            time_scale = rearrange(time_scale, "b d -> b d 1")
            time_shift = rearrange(time_shift, "b d -> b d 1")
            out = out * (time_scale + 1) + time_shift
        return out + self.proj(x)

class Down(nn.Module):
    def __init__(self, dim_in, dim_out, time_dim=-1, long_term=False):
        super().__init__()
        self.block1 = ResidualBlock(dim_in=dim_out, dim_out=dim_out, time_dim=time_dim, long_term=long_term)
        self.down = nn.Sequential(TemporalConv1d(dim_in=dim_in, dim_out=dim_out, kernel_size=3, stride=2,
                                                 long_term=long_term))
    def forward(self, x, time_embed=None):
        x = self.down(x)
        return self.block1(x, time_embed)

class Up(nn.Module):
    def __init__(self, dim_in, dim_out, time_dim=-1, long_term=False):
        super().__init__()
        self.block1 = ResidualBlock(dim_in=dim_out, dim_out=dim_out, time_dim=time_dim, long_term=long_term)
        self.up = nn.Sequential(
            TemporalConv1d(dim_in=dim_in, dim_out=dim_out, kernel_size=3, stride=1, long_term=long_term),
            nn.Upsample(scale_factor=2, mode="linear"),
        )
    def forward(self, x, time_embed=None):
        x = self.up(x)
        return self.block1(x, time_embed)


class BottleneckAttention(nn.Module):
    """Pre-norm temporal self-attention with a residual connection (10 s model only)."""
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):  # x: (B*P, C, T)
        res = x
        x = rearrange(x, "b c t -> b t c")
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        x = rearrange(x, "b t c -> b c t")
        return x + res


# --------------------------
# Canonicalization helpers
# --------------------------
def apply_normalization_per_person(Seq, R, T):
    n_person = Seq.size(2)
    Seq_for_pid = []
    for pid in range(n_person):
        Seq_other = rearrange(Seq.clone(), "b t p d -> (b p) t d")
        R_pid = repeat(R[:, pid], "b d1 d2 -> (b p) d1 d2", p=n_person)
        T_pid = repeat(T[:, pid], "b d -> (b p) 1 d", p=n_person)
        Seq_other = torch.bmm(Seq_other - T_pid, R_pid)
        Seq_other = rearrange(Seq_other, "(b p) t d -> b t p d", p=n_person)
        Seq_for_pid.append(Seq_other)
    Seq_for_pid = rearrange(torch.stack(Seq_for_pid), "p2 b t p1 d -> b t p1 p2 d")
    return Seq_for_pid

def undo_normalization_per_person(Seq, R, T):
    n_person = Seq.size(2)
    Seq = rearrange(Seq, "b t p d -> (b p) t d")
    R_T = rearrange(R, "b p d1 d2 -> (b p) d2 d1")
    T = rearrange(T, "b p d -> (b p) 1 d")
    return rearrange(torch.bmm(Seq, R_T) + T, "(b p) t d -> b t p d", p=n_person)


# --------------------------
# MotionModel with Object-Conditioned Fusion
# --------------------------
class MotionModel(DiffusionModel):
    def __init__(
        self,
        n_in,
        n_frames,
        skel: Skeleton,
        fourier_dim=64,
        hidden_dim=256,
        dropout=0.1,
        obj_feat_dim: int = 36,  # default object feature size (8*3 + categorical)
        obj_token_dim: int = None,  # if None defaults to hidden_dim//4
        obj_heads: int = 4,
        mask_past_in_film: bool = True,   # causality guard
        # NEW: social pooling ablation parameters
        social_pooling: str = "mean",  # "mean", "max", "attention", "topk"
        social_topk_k: int = 3,        # number of neighbors for top-k
        social_topk_agg: str = "mean", # aggregation for top-k: "mean", "max", "attention"
        # "hik_2s" / "hoim3_2s": short-term model (same network, different skeleton).
        # "hik_10s": long-term model, which adds dilated,
        # centred, replicate-padded convs, a learned temporal positional encoding
        # and self-attention at the bottleneck.
        setting: str = "hik_2s",
    ):
        super().__init__(skel=skel)
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting '{setting}', expected one of {SETTINGS}")
        self.n_in = n_in
        self.n_frames = n_frames
        self.setting = setting
        long_term = setting == "hik_10s"
        self.long_term = long_term
        self.mask_past_in_film = mask_past_in_film
        self.social_pooling_type = social_pooling

        pose_dim = self.jd()
        hidden_others = hidden_dim // 4
        if obj_token_dim is None:
            obj_token_dim = hidden_others

        time_dim = fourier_dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(fourier_dim),
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.proj = nn.Conv1d(pose_dim, hidden_dim, kernel_size=1, padding=0)

        if long_term:
            # learnable temporal positional encoding, added to the self-stream input
            self.temporal_pe = nn.Parameter(torch.randn(1, hidden_dim, n_frames) * 0.02)
            # unused in forward; kept so that released 10 s checkpoints load with strict=True
            self.rel_pos_bias = nn.Parameter(torch.zeros(1, 1, n_frames))

        lt = dict(long_term=long_term)

        # context encoder over "others"
        self.down1_others = Down(dim_in=pose_dim, dim_out=hidden_others, time_dim=time_dim, **lt)
        self.down2_others = Down(dim_in=hidden_others, dim_out=hidden_others, time_dim=time_dim, **lt)
        self.down3_others = Down(dim_in=hidden_others, dim_out=hidden_others, time_dim=time_dim, **lt)

        # NEW: Social pooling module selection
        if social_pooling == "mean":
            self.social_pool = SocialMeanPooling()
        elif social_pooling == "max":
            self.social_pool = SocialMaxPooling()
        elif social_pooling == "attention":
            self.social_pool = SocialAttentionPooling(d_model=hidden_others, n_heads=4)
        elif social_pooling == "topk":
            self.social_pool = SocialTopKPooling(
                d_model=hidden_others, 
                k=social_topk_k, 
                aggregation=social_topk_agg
            )
        else:
            raise ValueError(f"Unknown social_pooling type: {social_pooling}")

        # UNet trunk
        self.down1 = Down(dim_in=hidden_dim, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)
        self.down2 = Down(dim_in=hidden_dim * 2, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)
        self.down3 = Down(dim_in=hidden_dim * 2, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)
        self.res1  = ResidualBlock(dim_in=hidden_dim * 2, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)

        self.up3 = Up(dim_in=hidden_dim * 2 + hidden_dim * 2, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)
        self.up2 = Up(dim_in=hidden_dim * 2 + hidden_dim * 2, dim_out=hidden_dim * 2, time_dim=time_dim, **lt)
        self.up1 = Up(dim_in=hidden_dim * 2 + hidden_dim * 2, dim_out=hidden_dim, time_dim=time_dim, **lt)

        self.final_res = ResidualBlock(dim_in=hidden_dim + hidden_dim, dim_out=hidden_dim, time_dim=time_dim, **lt)
        self.to_pose = nn.Conv1d(in_channels=hidden_dim, out_channels=pose_dim, kernel_size=1, padding=0)

        if long_term:
            # global temporal context on the compressed sequence
            self.bottleneck_attn = BottleneckAttention(dim=hidden_dim * 2, heads=8)

        self.merge_context = nn.Conv1d(hidden_dim * 2 + hidden_others, hidden_dim * 2, kernel_size=1, padding=0)

        # ---------- NEW: object token pathway ----------
        self.obj_feat_dim = obj_feat_dim
        self.obj_token_dim = obj_token_dim
        self.obj_token_encoder = ObjTokenEncoder(in_dim=self.obj_feat_dim, d_model=self.obj_token_dim)

        # per-scale projections + FiLM (d_h matches feature channels at that scale)
        d_h_big = hidden_dim * 2
        d_h_small = hidden_dim * 2
 
        # project tokens to channel dim per scale
        self.obj_proj_d1 = nn.Linear(self.obj_token_dim, d_h_big)
        self.obj_proj_d2 = nn.Linear(self.obj_token_dim, d_h_big)
        self.obj_proj_d3 = nn.Linear(self.obj_token_dim, d_h_big)
        self.obj_proj_u3 = nn.Linear(self.obj_token_dim, d_h_big)
        self.obj_proj_u2 = nn.Linear(self.obj_token_dim, d_h_big)
        self.obj_proj_u1 = nn.Linear(self.obj_token_dim, d_h_small)

        # FiLM at each scale
        self.obj_film_d1 = ObjXAttnFiLM(d_h=d_h_big, n_heads=obj_heads)
        self.obj_film_d2 = ObjXAttnFiLM(d_h=d_h_big, n_heads=obj_heads)
        self.obj_film_d3 = ObjXAttnFiLM(d_h=d_h_big, n_heads=obj_heads)
        self.obj_film_u3 = ObjXAttnFiLM(d_h=d_h_big, n_heads=obj_heads)
        self.obj_film_u2 = ObjXAttnFiLM(d_h=d_h_big, n_heads=obj_heads)
        self.obj_film_u1 = ObjXAttnFiLM(d_h=d_h_small, n_heads=obj_heads)
        # ------------------------------------------------

    # --------------- small helpers ---------------
    def _make_obj_tokens(self, objects_canon, valid_obj, presence_ref, B, P, T_len, device, proj):
        """
        objects_canon: (B, P, M, Fin)  person-canonical feat per object
        valid_obj:    (B, M)          boolean
        presence_ref: (B, P)          boolean (person present at reference frame)
        Returns:
          O_proj:   (B, T_len, P, M, d_h)  time-broadcast tokens projected to the scale channels
          O_mask:   (B, T_len, P, M)       validity mask per time/person/object
        """
        if objects_canon is None:
            return None, None

        B2, P2, M, Fin = objects_canon.shape
        assert B2 == B and P2 == P, "objects_canon size mismatch"

        # pad/trim to expected feature dim
        if Fin != self.obj_feat_dim:
            if Fin > self.obj_feat_dim:
                objects_canon = objects_canon[..., :self.obj_feat_dim]
            else:
                pad = torch.zeros(B, P, M, self.obj_feat_dim - Fin, device=objects_canon.device, dtype=objects_canon.dtype)
                objects_canon = torch.cat([objects_canon, pad], dim=-1)

        # encode tokens (B,P,M,d_tok)
        O_tok = self.obj_token_encoder(objects_canon)

        # project to current scale channels
        O_proj_PMdh = proj(O_tok)  # (B,P,M,d_h)

        # broadcast to time length
        O_proj = O_proj_PMdh.unsqueeze(1).expand(B, T_len, P, M, O_proj_PMdh.size(-1)).contiguous()

        # build mask: valid object AND person present at ref; (and optionally: mask past)
        obj_mask = valid_obj.bool().unsqueeze(1).unsqueeze(2).expand(B, T_len, P, M)  # (B,T,P,M)
        pres_mask = presence_ref.bool().unsqueeze(1).unsqueeze(-1).expand(B, T_len, P, M)
        mask = obj_mask & pres_mask  # (B,T,P,M)
        return O_proj, mask


    def _apply_film_scale(self, feat_bpdt, B, P, O_proj, O_mask, film_module):
        """
        feat_bpdt: (B*P, C, T')   person features at this scale (channels-first)
        O_proj:    (B,T',P,M,d_h) projected object tokens at this scale
        O_mask:    (B,T',P,M)     True=valid token
        """
        if (O_proj is None) or (O_mask is None):
            return feat_bpdt  # no objects provided → noop

        BP, C, T = feat_bpdt.shape
        assert BP == B * P, f"shape mismatch: got {BP} vs {B}*{P}"

        # reshape features to (B,T,P,C)
        H = rearrange(feat_bpdt, "(b p) c t -> b t p c", b=B, p=P)

        # boolean, contiguous
        O_mask = O_mask.to(torch.bool).contiguous()

        # causality guard: do not condition on past frames if configured
        if self.mask_past_in_film and T >= self.n_in:
            O_mask = O_mask.clone()
            O_mask[:, :self.n_in] = False

        # positions with at least one valid object token
        any_valid = O_mask.view(B, T, P, -1).any(dim=-1)  # (B,T,P)

        # Fast path: if nothing is valid anywhere, skip FiLM entirely
        if not any_valid.any():
            return feat_bpdt

        # Run FiLM
        H_fused = film_module(H, O_proj, obj_mask=O_mask)  # (B,T,P,C)

        # Where no valid keys existed, keep original H to avoid NaNs (safe blend)
        H_out = torch.where(any_valid.unsqueeze(-1), H_fused, H)

        return rearrange(H_out, "b t p c -> (b p) c t")



    # --------------- forward ---------------
    def forward(self, X_t, time, batch, X_cond):
        """
        :param X_t:   (B, T, P, JD)   fully noised
        :param time:  (B,)            diffusion steps
        :param batch: dict with 'mask' (B, T, P), optional 'objects' (B, M, D), 'objects_mask' (B, M)
        :param X_cond:(B, n_in, P, JD) clean past
        """
        n_batch = X_t.size(0)
        n_frames = X_t.size(1)
        n_person = X_t.size(2)
        n_in = self.n_in

        assert X_cond.size(1) == n_in, f"X_cond time dim {X_cond.size(1)} != n_in {n_in}"

        # timestep embedding
        time = repeat(time, "b -> (b p)", p=n_person)
        t = self.time_mlp(time)

        # presence masks
        if "mask" not in batch:
            raise ValueError("batch['mask'] required")
        presence = batch["mask"].bool().to(X_t.device)      # (B,T,P)
        presence_ref = presence[:, n_in - 1, :]             # (B,P)

        # SE(3) from clean past (last observed)
        Xc_loc = X_cond[:, :, :, :3]
        Xc_rot = X_cond[:, :, :, 3:6]
        T_ref = Xc_loc[:, n_in - 1, :, :].clone()           # (B,P,3)
        Xrot_ref = Xc_rot[:, n_in - 1, :, :]                # (B,P,3)
        rads = torch.atan2(Xrot_ref[:, :, 1], Xrot_ref[:, :, 0])
        R = tn_rot3d_c(rearrange(rads, "b p -> (b p) 1"))
        R = rearrange(R, "(b p) d1 d2 -> b p d1 d2", p=n_person)  # (B,P,3,3)

        # build inpainting input: clean past + noisy future
        X_in = X_t.clone()
        X_in[:, :n_in] = X_cond

        # canonicalize
        X_in_pos = X_in[..., :3]
        X_in_rest = X_in[..., 3:]
        X_in_pos = apply_normalization_per_person(X_in_pos, R, T_ref)  # (B,T,P1,P2,3)

        X_in_rest_pair = repeat(X_in_rest, "b t p1 d -> b t p1 p2 d", p2=n_person)
        X_in_rot = X_in_rest_pair[..., :3]
        X_in_rest_tail = X_in_rest_pair[..., 3:]
        R_rot = repeat(R, "b p d1 d2 -> (b p p2) d1 d2", p2=n_person)
        X_in_rot = rearrange(X_in_rot, "b t p1 p2 d -> (b p1 p2) t d")
        X_in_rot = torch.bmm(X_in_rot, R_rot)
        X_in_rot = rearrange(X_in_rot, "(b p1 p2) t d -> b t p1 p2 d", p1=n_person, p2=n_person)

        X_in_all = torch.cat([X_in_pos, X_in_rot, X_in_rest_tail], dim=4)  # (B,T,P1,P2,D_pair)


        # pairwise masking
        presence_t = presence.unsqueeze(3)              # (B,T,P1,1)
        presence_ref_exp = presence_ref.unsqueeze(1).unsqueeze(2)  # (B,1,1,P2)
        mask_pair = (presence_t & presence_ref_exp).to(X_in_all.dtype)
        X_in_all = X_in_all * mask_pair.unsqueeze(-1)

        # ------------- objects: canonicalize + tokens -------------
        objects_canon = None
        valid_obj = None
        if ("objects" in batch) and ("objects_mask" in batch):
            objects = batch["objects"]
            objects_mask = batch["objects_mask"]
            objects = objects.to(X_t.device) if torch.is_tensor(objects) else torch.from_numpy(objects).to(X_t.device)
            objects_mask = objects_mask.to(X_t.device) if torch.is_tensor(objects_mask) else torch.from_numpy(objects_mask).to(X_t.device)

            assert objects.dim() == 3, "objects must be (B, M, D)"
            B_obj, M, D_total = objects.shape
            assert B_obj == n_batch

            if D_total < 24:
                raise ValueError("objects feature dim too small; need >= 24 for 8*3 vertices")

            spatial = objects[..., :24].reshape(n_batch, M, 8, 3)      # (B,M,8,3)
            categorical = objects[..., 24:]                             # (B,M, D_cat) (possibly 0)
            valid_obj = objects_mask.bool()                             # (B,M)

            # per-person canonicalization of object vertices
            centered = spatial.unsqueeze(1) - T_ref.unsqueeze(2).unsqueeze(3)     # (B,P,M,8,3)
            bp = n_batch * n_person
            centered_flat = centered.reshape(bp, M * 8, 3).contiguous()
            R_flat = R.reshape(bp, 3, 3).contiguous()
            normalized_flat = torch.bmm(centered_flat, R_flat)                     # (B*P, M*8, 3)
            normalized = normalized_flat.view(n_batch, n_person, M, 8, 3)          # (B,P,M,8,3)

            # apply validity & person presence at ref
            valid_mask = valid_obj.unsqueeze(1).unsqueeze(3).unsqueeze(4)          # (B,1,M,1,1)
            normalized = normalized * valid_mask.to(normalized.dtype)
            pres_ref_mask = presence_ref.unsqueeze(2).unsqueeze(3).unsqueeze(4).to(normalized.dtype)  # (B,P,1,1,1)
            normalized = normalized * pres_ref_mask

            norm_flat24 = normalized.reshape(n_batch, n_person, M, 24)             # (B,P,M,24)
            if categorical.numel() == 0:
                cat_per_person = torch.zeros((n_batch, n_person, M, 0), device=objects.device, dtype=objects.dtype)
            else:
                cat_per_person = categorical.unsqueeze(1).expand(n_batch, n_person, M, categorical.shape[2]).contiguous()
                cat_per_person = cat_per_person * valid_obj.unsqueeze(1).unsqueeze(3).to(cat_per_person.dtype)
            objects_canon = torch.cat([norm_flat24, cat_per_person], dim=-1)       # (B,P,M, Fin)

        # -----------------------------------------
        # --- Social Context (Social) and Main (X_self)
        # -----------------------------------------
        X_self_list, Social_others_list = [], []
        for pid in range(n_person):
            X_self_list.append(X_in_all[:, :, pid, pid])  # (B,T,D_self)
            x_others = rearrange(X_in_all[:, :, pid], "b t p d -> (b p) d t")  # (B*P, D, T)
            d1 = self.down1_others(x_others, t)
            d2 = self.down2_others(d1, t)
            d3 = self.down3_others(d2, t)  # (B*P, d_Social, T')
            
            # Reshape for social pooling: (B, P, D, T')
            d3_reshaped = rearrange(d3, "(b p) d tt -> b p d tt", b=n_batch, p=n_person)
            Social_others_list.append(d3_reshaped)

        # Stack all pivots: we now have per-pivot social features
        # Social_others_list[pid] has shape (B, P, D, T') for each person pid viewing others
        
        Social_list = []
        for pid in range(n_person):
            d3_for_pid = Social_others_list[pid]  # (B, P, D, T')
            # Apply social pooling with presence_ref mask
            d3_pooled = self.social_pool(d3_for_pid, mask=presence_ref)  # (B, D, T')
            Social_list.append(d3_pooled)

        Social = rearrange(torch.stack(Social_list), "p b d t -> (b p) d t")  # (B*P, d_Social, T')
        X_self = rearrange(torch.stack(X_self_list), "p b t jd -> (b p) jd t")     # (B*P, JD, T)

        # --- UNet trunk ---
        x = self.proj(X_self)

        if self.long_term:
            T_actual = x.size(2)
            if T_actual <= self.n_frames:
                x = x + self.temporal_pe[:, :, :T_actual]
            else:
                pe = self.temporal_pe.repeat(1, 1, (T_actual // self.n_frames) + 1)
                x = x + pe[:, :, :T_actual]

        d1 = self.down1(x, t)        # (B*P, Cb, T1)
        d2 = self.down2(d1, t)       # (B*P, Cb, T2)
        d3 = self.down3(d2, t)       # (B*P, Cb, T3)
        h1 = self.res1(d3, t)        # (B*P, Cb, T3)

        if self.long_term:
            h1 = self.bottleneck_attn(h1)

        # merge context
        h2 = self.merge_context(torch.cat([h1, Social], dim=1))  # align channels

        # -------------------------------
        # NEW: build object tokens (time-broadcast) once, then reuse
        # -------------------------------
        B, P = n_batch, n_person
        device = X_t.device

        # Prepare projected tokens and masks for each temporal scale
        O_d1, M_d1 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, d1.size(-1), device, self.obj_proj_d1)
        O_d2, M_d2 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, d2.size(-1), device, self.obj_proj_d2)
        O_d3, M_d3 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, d3.size(-1), device, self.obj_proj_d3)
        O_u3, M_u3 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, h2.size(-1), device, self.obj_proj_u3)

        # Apply FiLM at bottleneck and downs
        d1 = self._apply_film_scale(d1, B, P, O_d1, M_d1, self.obj_film_d1)
        d2 = self._apply_film_scale(d2, B, P, O_d2, M_d2, self.obj_film_d2)
        d3 = self._apply_film_scale(d3, B, P, O_d3, M_d3, self.obj_film_d3)
        h2 = self._apply_film_scale(h2, B, P, O_u3, M_u3, self.obj_film_u3)


        # decoder
        u3 = self.up3(torch.cat([h2, d3], dim=1), t)                 # (B*P, Cb, Tu3)
        O_u2, M_u2 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, u3.size(-1), device, self.obj_proj_u2)
        u3 = self._apply_film_scale(u3, B, P, O_u2, M_u2, self.obj_film_u2)


        u2 = self.up2(torch.cat([u3, d2], dim=1), t)                 # (B*P, Cb, Tu2)
        O_u1, M_u1 = self._make_obj_tokens(objects_canon, valid_obj, presence_ref, B, P, u2.size(-1), device, self.obj_proj_u1)

        u2 = self._apply_film_scale(u2, B, P, O_u1, M_u1, self.obj_film_u1)



        u1 = self.up1(torch.cat([u2, d1], dim=1), t)                 # (B*P, Cs, Tu1)

        final_inp = torch.cat([u1, x], dim=1)
        pose_out = self.to_pose(self.final_res(final_inp, t))        # (B*P, JD, Tu1)

        # reshape to (B,T,P,JD)
        pose_out = rearrange(pose_out, "(b p) jd t -> b t p jd", p=n_person, b=n_batch)

        # de-canonicalize
        pose_out_loc = pose_out[..., :3]
        pose_out_rot = pose_out[..., 3:6]
        pose_out_rest = pose_out[..., 6:]

        pose_out_loc = undo_normalization_per_person(pose_out_loc, R=R, T=T_ref)
        R_T = rearrange(R, "b p d1 d2 -> (b p) d2 d1")
        pose_out_rot = rearrange(pose_out_rot, "b t p d -> (b p) t d")
        pose_out_rot = torch.bmm(pose_out_rot, R_T)
        pose_out_rot = rearrange(pose_out_rot, "(b p) t d -> b t p d", p=n_person)

        pose_out = torch.cat([pose_out_loc, pose_out_rot, pose_out_rest], dim=3)

        # final presence mask
        pose_out = pose_out * presence.float().unsqueeze(-1)
        return pose_out
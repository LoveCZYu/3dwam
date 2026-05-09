"""Point-cloud latent encoder for xyz + PTv3 point features.

This module is intentionally standalone. It does not depend on a dataloader
path or checkpoint path. Feed it tensors produced by your point pipeline:

    xyz:        [B, N, 3]
    point_feat: [B, N, F_p]
    t_point:    [B] or [B, 1], optional diffusion/flow timestep

The encoder returns point tokens [B, N, D]. The included point_head maps
DiT output tokens back to a velocity/noise target with shape [B, N, 3 + F_p].
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _as_xyz_bounds(
    xyz_bounds: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor | None:
    """Normalize supported xyz_bounds inputs to a tensor with shape [2, 3]."""

    if xyz_bounds is None:
        return None
    if isinstance(xyz_bounds, tuple):
        if len(xyz_bounds) != 2:
            raise ValueError("xyz_bounds tuple must be (xyz_min, xyz_max)")
        xyz_min, xyz_max = xyz_bounds
        xyz_bounds = torch.stack([torch.as_tensor(xyz_min), torch.as_tensor(xyz_max)], dim=0)
    else:
        xyz_bounds = torch.as_tensor(xyz_bounds)
    if xyz_bounds.shape != (2, 3):
        raise ValueError(f"xyz_bounds must have shape [2, 3], got {tuple(xyz_bounds.shape)}")
    return xyz_bounds.float()


def normalize_xyz_to_unit_range(
    xyz: torch.Tensor,
    xyz_bounds: torch.Tensor,
    *,
    clamp: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map xyz to [-1, 1] using fixed bounds.

    Args:
        xyz: [B, N, 3]
        xyz_bounds: [2, 3], where row 0 is min and row 1 is max.
        clamp: Whether to clamp normalized coordinates to [-1, 1].
        eps: Prevents divide-by-zero for degenerate bounds.
    """

    xyz_min = xyz_bounds[0].to(device=xyz.device, dtype=xyz.dtype)
    xyz_max = xyz_bounds[1].to(device=xyz.device, dtype=xyz.dtype)
    scale = (xyz_max - xyz_min).clamp_min(eps)
    xyz_norm = 2.0 * (xyz - xyz_min) / scale - 1.0
    if clamp:
        xyz_norm = xyz_norm.clamp(-1.0, 1.0)
    return xyz_norm


def concat_xyz_feat(xyz: torch.Tensor, point_feat: torch.Tensor) -> torch.Tensor:
    """Concat xyz and point features into a native point latent [B, N, 3 + F_p]."""

    _validate_xyz_and_feat(xyz, point_feat)
    return torch.cat([xyz, point_feat], dim=-1)


def split_xyz_feat(point_latent: torch.Tensor, point_feat_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split native point latent [B, N, 3 + F_p] into xyz and point features."""

    if point_latent.ndim != 3:
        raise ValueError(f"point_latent must have shape [B, N, 3 + F_p], got {tuple(point_latent.shape)}")
    expected_dim = 3 + int(point_feat_dim)
    if point_latent.shape[-1] != expected_dim:
        raise ValueError(
            f"point_latent last dim must be 3 + point_feat_dim = {expected_dim}, "
            f"got {point_latent.shape[-1]}"
        )
    return point_latent[..., :3], point_latent[..., 3:]


def _validate_xyz_and_feat(xyz: torch.Tensor, point_feat: torch.Tensor) -> None:
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must have shape [B, N, 3], got {tuple(xyz.shape)}")
    if point_feat.ndim != 3:
        raise ValueError(f"point_feat must have shape [B, N, F_p], got {tuple(point_feat.shape)}")
    if xyz.shape[:2] != point_feat.shape[:2]:
        raise ValueError(
            "xyz and point_feat must share [B, N]; "
            f"got xyz={tuple(xyz.shape)}, point_feat={tuple(point_feat.shape)}"
        )


class FourierXYZEmbedding(nn.Module):
    """Fourier positional embedding for xyz coordinates.

    If xyz_bounds is provided, input xyz is first normalized to [-1, 1].
    If xyz is already normalized, leave xyz_bounds=None.
    """

    def __init__(
        self,
        num_freqs: int = 10,
        out_dim: int = 3072,
        *,
        xyz_bounds: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
        clamp_normalized_xyz: bool = True,
        freq_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if num_freqs <= 0:
            raise ValueError(f"num_freqs must be positive, got {num_freqs}")
        self.num_freqs = int(num_freqs)
        self.out_dim = int(out_dim)
        self.clamp_normalized_xyz = bool(clamp_normalized_xyz)
        self.freq_scale = float(freq_scale)

        bounds = _as_xyz_bounds(xyz_bounds)
        if bounds is None:
            self.register_buffer("xyz_bounds", None, persistent=False)
        else:
            self.register_buffer("xyz_bounds", bounds, persistent=True)

        freq_bands = 2.0 ** torch.arange(self.num_freqs, dtype=torch.float32)
        self.register_buffer("freq_bands", freq_bands, persistent=False)

        in_dim = 3 * (2 * self.num_freqs)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"xyz must have shape [B, N, 3], got {tuple(xyz.shape)}")
        if self.xyz_bounds is not None:
            xyz = normalize_xyz_to_unit_range(
                xyz,
                self.xyz_bounds,
                clamp=self.clamp_normalized_xyz,
            )

        freqs = self.freq_bands.to(device=xyz.device, dtype=xyz.dtype) * self.freq_scale
        angles = xyz[..., None] * freqs
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        emb = emb.flatten(-2)
        return self.proj(emb)


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by a small projection MLP."""

    def __init__(self, out_dim: int = 3072, *, max_period: float = 10000.0) -> None:
        super().__init__()
        if out_dim <= 0:
            raise ValueError(f"out_dim must be positive, got {out_dim}")
        self.out_dim = int(out_dim)
        self.max_period = float(max_period)
        self.proj = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.ndim == 0:
            timestep = timestep.reshape(1)
        if timestep.ndim == 2 and timestep.shape[-1] == 1:
            timestep = timestep.squeeze(-1)
        if timestep.ndim != 1:
            raise ValueError(f"timestep must have shape [B] or [B, 1], got {tuple(timestep.shape)}")

        half_dim = self.out_dim // 2
        proj_dtype = self.proj[0].weight.dtype
        if half_dim == 0:
            emb = timestep.to(dtype=proj_dtype).reshape(-1, 1)
            return self.proj(emb)

        exponent = -math.log(self.max_period) * torch.arange(
            half_dim,
            device=timestep.device,
            dtype=torch.float32,
        ) / max(half_dim - 1, 1)
        freqs = exponent.exp()
        args = timestep.float().reshape(-1, 1) * freqs.reshape(1, -1)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.shape[-1] < self.out_dim:
            emb = torch.nn.functional.pad(emb, (0, self.out_dim - emb.shape[-1]))
        emb = emb.to(dtype=proj_dtype)
        return self.proj(emb)


class PointCloudLatentEncoder(nn.Module):
    """Embed noisy 3D point latents into DiT-width point tokens.

    Args:
        point_feat_dim: F_p, the feature dimension after PTv3 or another point
            feature extractor.
        latent_dim: D, the DiT hidden size.
        num_freqs: Number of Fourier bands for xyz.
        xyz_bounds: Optional fixed bounds [2, 3] used to normalize xyz to [-1, 1].
        add_modality_embedding: Add a learned point-token type embedding.
        add_timestep_embedding: Add timestep embedding when t_point is supplied.

    Forward inputs:
        Either pass xyz and point_feat separately, or pass point_latent with
        shape [B, N, 3 + F_p]. Keyword aliases noisy_xyz and noisy_point_feat
        are accepted to match diffusion training code.
    """

    def __init__(
        self,
        point_feat_dim: int,
        latent_dim: int = 3072,
        *,
        num_freqs: int = 10,
        xyz_bounds: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
        clamp_normalized_xyz: bool = True,
        freq_scale: float = 1.0,
        add_modality_embedding: bool = True,
        add_timestep_embedding: bool = True,
        timestep_max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        if point_feat_dim <= 0:
            raise ValueError(f"point_feat_dim must be positive, got {point_feat_dim}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        self.point_feat_dim = int(point_feat_dim)
        self.latent_dim = int(latent_dim)
        self.add_timestep_embedding = bool(add_timestep_embedding)

        self.point_feat_embed = nn.Sequential(
            nn.Linear(self.point_feat_dim, self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        self.point_xyz_embed = FourierXYZEmbedding(
            num_freqs=num_freqs,
            out_dim=self.latent_dim,
            xyz_bounds=xyz_bounds,
            clamp_normalized_xyz=clamp_normalized_xyz,
            freq_scale=freq_scale,
        )

        if add_modality_embedding:
            self.point_mod_embed = nn.Parameter(torch.zeros(self.latent_dim))
        else:
            self.register_parameter("point_mod_embed", None)

        if self.add_timestep_embedding:
            self.time_embedding = TimestepEmbedding(
                self.latent_dim,
                max_period=timestep_max_period,
            )
        else:
            self.time_embedding = None

        self.point_head = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, 3 + self.point_feat_dim),
        )

    def forward(
        self,
        xyz: torch.Tensor | None = None,
        point_feat: torch.Tensor | None = None,
        *,
        noisy_xyz: torch.Tensor | None = None,
        noisy_point_feat: torch.Tensor | None = None,
        point_latent: torch.Tensor | None = None,
        t_point: torch.Tensor | None = None,
        return_dict: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | None]:
        """Return point tokens with shape [B, N, D]."""

        if noisy_xyz is not None:
            xyz = noisy_xyz
        if noisy_point_feat is not None:
            point_feat = noisy_point_feat

        if point_latent is not None:
            if xyz is not None or point_feat is not None:
                raise ValueError("Pass either point_latent or xyz/point_feat, not both")
            xyz, point_feat = split_xyz_feat(point_latent, self.point_feat_dim)
        if xyz is None or point_feat is None:
            raise ValueError("Expected xyz and point_feat, or point_latent")

        _validate_xyz_and_feat(xyz, point_feat)
        if point_feat.shape[-1] != self.point_feat_dim:
            raise ValueError(
                f"point_feat last dim must be {self.point_feat_dim}, got {point_feat.shape[-1]}"
            )

        feat_token = self.point_feat_embed(point_feat)
        xyz_token = self.point_xyz_embed(xyz)
        point_tokens = feat_token + xyz_token

        if self.point_mod_embed is not None:
            point_tokens = point_tokens + self.point_mod_embed.to(
                device=point_tokens.device,
                dtype=point_tokens.dtype,
            )[None, None, :]

        t_emb = None
        if t_point is not None:
            if self.time_embedding is None:
                raise ValueError("t_point was provided but add_timestep_embedding=False")
            if t_point.shape[0] != xyz.shape[0]:
                raise ValueError(f"t_point batch must be {xyz.shape[0]}, got {t_point.shape[0]}")
            t_emb = self.time_embedding(t_point.to(device=point_tokens.device))
            point_tokens = point_tokens + t_emb[:, None, :].to(dtype=point_tokens.dtype)

        if not return_dict:
            return point_tokens

        return {
            "point_tokens": point_tokens,
            "feat_token": feat_token,
            "xyz_token": xyz_token,
            "timestep_token": t_emb,
            "xyz": xyz,
            "point_feat": point_feat,
        }

    def velocity_from_tokens(self, point_tokens: torch.Tensor) -> torch.Tensor:
        """Map DiT point output tokens to [B, N, 3 + F_p]."""

        if point_tokens.ndim != 3 or point_tokens.shape[-1] != self.latent_dim:
            raise ValueError(
                f"point_tokens must have shape [B, N, {self.latent_dim}], "
                f"got {tuple(point_tokens.shape)}"
            )
        return self.point_head(point_tokens)

    def split_velocity(self, v_point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split predicted velocity into xyz velocity and feature velocity."""

        return split_xyz_feat(v_point, self.point_feat_dim)


__all__ = [
    "FourierXYZEmbedding",
    "PointCloudLatentEncoder",
    "TimestepEmbedding",
    "concat_xyz_feat",
    "normalize_xyz_to_unit_range",
    "split_xyz_feat",
]

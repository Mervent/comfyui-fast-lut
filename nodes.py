"""ApplyLUTFast – GPU-accelerated LUT application via torch.grid_sample.

Replaces the slow colour-science CPU interpolation with native PyTorch
trilinear interpolation on GPU.  All arithmetic stays on the input device
— no numpy round-trips, no per-image Python loop.

Only the CUBE file *parsing* still uses colour-science (cached).
The actual LUT interpolation is pure PyTorch.
"""

import os
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from colour.io.luts.iridas_cube import read_LUT_IridasCube


@lru_cache(maxsize=16)
def _load_lut(path: str):
    """Parse a .cube file once and cache the result."""
    return read_LUT_IridasCube(path)


# (file_path, clip_values, device_str) → torch.Tensor
_lut_tensor_cache: dict[tuple, torch.Tensor] = {}


def _get_lut_tensor(
    path: str, lut, clip_values: bool, device: torch.device,
) -> torch.Tensor:
    """Return the LUT table as a torch tensor, cached per (path, clip, device).

    3D LUTs are reshaped to (1, 3, N, N, N) for grid_sample.
    1D LUTs stay as (N, 3).
    """
    key = (path, clip_values, str(device))
    cached = _lut_tensor_cache.get(key)
    if cached is not None:
        return cached

    table = torch.from_numpy(lut.table.copy()).float()
    is_3d = table.ndim == 4

    if clip_values:
        domain = lut.domain
        if (domain[0].max() == domain[0].min()
                and domain[1].max() == domain[1].min()):
            table = table.clamp(float(domain[0, 0]), float(domain[1, 0]))
        else:
            for ch in range(3):
                lo, hi = float(domain[0, ch]), float(domain[1, ch])
                if is_3d:
                    table[..., ch] = table[..., ch].clamp(lo, hi)
                else:
                    table[:, ch] = table[:, ch].clamp(lo, hi)

    if is_3d:
        # (N, N, N, 3) → (1, 3, N, N, N)  [batch, channels, R, G, B]
        table = table.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    table = table.to(device)
    _lut_tensor_cache[key] = table
    return table


LUTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "luts")


class ApplyLUTFast:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "lut_file": (sorted(
                    f for f in os.listdir(LUTS_DIR)
                    if f.lower().endswith(".cube")
                ),),
                "gamma_correction": ("BOOLEAN", {"default": True}),
                "clip_values": ("BOOLEAN", {"default": True}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.1,
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "essentials/image processing"

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #
    def execute(self, image, lut_file, gamma_correction, clip_values, strength):
        device = image.device
        path = os.path.join(LUTS_DIR, lut_file)
        lut = _load_lut(path)
        lut.name = lut_file  # keep original behaviour

        lut_t = _get_lut_tensor(path, lut, clip_values, device)
        is_3d = lut.table.ndim == 4

        # --- domain scaling (all on device) ---
        domain = torch.tensor(lut.domain, dtype=image.dtype, device=device)
        default = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            dtype=image.dtype, device=device,
        )
        non_default_domain = not torch.equal(domain, default)
        dom_scale = (domain[1] - domain[0]) if non_default_domain else None

        img = image  # no copy needed — every op below creates a new tensor

        if non_default_domain:
            img = img * dom_scale + domain[0]

        if gamma_correction:
            img = img.clamp(min=0.0).pow(1.0 / 2.2)

        # --- LUT interpolation (the hot path) ---
        if is_3d:
            result = self._apply_3d(img, lut_t)
        else:
            result = self._apply_1d(img, lut_t)

        if gamma_correction:
            result = result.clamp(min=0.0).pow(2.2)

        if non_default_domain and dom_scale is not None:
            result = (result - domain[0]) / dom_scale

        if strength < 1.0:
            result = strength * result + (1.0 - strength) * image

        return (result,)

    # ------------------------------------------------------------------ #
    #  3D LUT  — F.grid_sample trilinear interpolation on GPU             #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_3d(img: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
        """img: (B, H, W, 3)  lut: (1, 3, N, N, N)"""
        B = img.shape[0]

        # grid_sample 3D maps  x → W,  y → H,  z → D
        # LUT layout is  (1, 3, R, G, B)  →  D=R, H=G, W=B
        grid = torch.stack(
            [img[..., 2], img[..., 1], img[..., 0]],  # B, G, R
            dim=-1,
        )
        grid = grid * 2.0 - 1.0          # [0, 1] → [−1, 1]
        grid = grid.unsqueeze(1)          # (B, 1, H, W, 3)

        out = F.grid_sample(
            lut.expand(B, -1, -1, -1, -1),
            grid,
            mode="bilinear",              # trilinear for 5-D input
            align_corners=True,
            padding_mode="border",
        )
        # (B, 3, 1, H, W) → (B, H, W, 3)
        return out.squeeze(2).permute(0, 2, 3, 1)

    # ------------------------------------------------------------------ #
    #  1D LUT  — vectorised linear interpolation per channel              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_1d(img: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
        """img: (B, H, W, 3)  lut: (N, 3)"""
        N = lut.shape[0]
        idx_f = img.float() * (N - 1)
        idx_lo = idx_f.floor().long().clamp(0, N - 2)
        frac = idx_f - idx_lo.float()

        ch = torch.arange(3, device=img.device).reshape(1, 1, 1, 3).expand_as(idx_lo)
        lo = lut[idx_lo, ch]
        hi = lut[idx_lo + 1, ch]
        return lo + frac * (hi - lo)

"""ComfyUI Custom Node: PhotoDeOil (真实感去油 / 去AI味节点)

Removes the glossy/plastic/over-saturated "AI look" from diffusion outputs using
physically motivated photographic post-processing:
  1. Subtle optical lens softness (removes razor-sharp synthetic pixel edges)
  2. Filmic specular highlight roll-off + highlight desaturation (kills waxy skin glare)
  3. Natural saturation & warm-skin oil suppression + matte shadow lift
  4. Clamped narrow-band DoG micro-texture recovery (restores skin pores / fabric weave)
  5. Organic luminance-weighted camera sensor grain (applied after lens softness)
"""

from __future__ import annotations

import math
from typing_extensions import override

import torch
import torch.nn.functional as F
import comfy.model_management as mm
from comfy_api.latest import ComfyExtension, io


def _gaussian_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x
    radius = max(1, int(math.ceil(sigma * 2.5)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    out = F.conv2d(out, kv, groups=c)
    return out


class PhotoDeOil(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PhotoDeOil",
            display_name="真实感去油 / Photo De-Oil",
            category="image/postprocessing",
            description=(
                "Suppresses AI plastic/oily highlights, oversaturation, and over-smoothed skin; "
                "adds subtle candid camera optics, micro-texture, and organic sensor grain."
            ),
            search_aliases=["deoil", "去油", "去AI", "realism", "film grain", "skin texture"],
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "strength",
                    default=0.85,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Overall blend strength between original image and de-oiled photographic output.",
                ),
                io.Float.Input(
                    "specular_rolloff",
                    default=0.40,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Compresses and desaturates waxy/oily skin highlights.",
                ),
                io.Float.Input(
                    "desaturate",
                    default=0.16,
                    min=0.0,
                    max=0.5,
                    step=0.02,
                    tooltip="Natural global and warm-skin saturation reduction to remove HDR/AI candy colors.",
                ),
                io.Float.Input(
                    "matte_lift",
                    default=0.025,
                    min=0.0,
                    max=0.10,
                    step=0.005,
                    tooltip="Subtle shadow black-point lift for natural indoor candid dynamic range.",
                ),
                io.Float.Input(
                    "contrast_relax",
                    default=0.08,
                    min=0.0,
                    max=0.35,
                    step=0.02,
                    tooltip="Softens harsh synthetic AI contrast.",
                ),
                io.Float.Input(
                    "micro_texture",
                    default=0.18,
                    min=0.0,
                    max=0.8,
                    step=0.02,
                    tooltip="Clamped high-frequency DoG micro-contrast to restore natural skin/fabric texture without halos.",
                ),
                io.Float.Input(
                    "film_grain",
                    default=0.016,
                    min=0.0,
                    max=0.10,
                    step=0.002,
                    tooltip="Luminance-weighted organic camera sensor / film grain (strongest in shadow-midtones).",
                ),
                io.Float.Input(
                    "chroma_grain",
                    default=0.004,
                    min=0.0,
                    max=0.04,
                    step=0.002,
                    tooltip="Subtle indoor high-ISO color sensor noise.",
                ),
                io.Float.Input(
                    "optical_softness",
                    default=0.12,
                    min=0.0,
                    max=0.5,
                    step=0.02,
                    tooltip="Subtle pre-sensor lens softness to remove digital razor-sharp AI edges.",
                ),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    step=1,
                    tooltip="Deterministic seed for reproducible camera grain.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        strength: float = 0.85,
        specular_rolloff: float = 0.40,
        desaturate: float = 0.16,
        matte_lift: float = 0.025,
        contrast_relax: float = 0.08,
        micro_texture: float = 0.18,
        film_grain: float = 0.016,
        chroma_grain: float = 0.004,
        optical_softness: float = 0.12,
        seed: int = 42,
    ) -> io.NodeOutput:
        if strength <= 0.0:
            return io.NodeOutput(image)

        device = mm.get_torch_device()
        out_device = mm.intermediate_device()
        orig_dtype = image.dtype

        has_alpha = image.shape[-1] == 4
        alpha = image[..., 3:4] if has_alpha else None
        src = image[..., :3].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        bchw = src.permute(0, 3, 1, 2)  # [B, 3, H, W]
        x = bchw

        # 1. Subtle pre-sensor optical lens softness (removes razor-sharp AI pixel edges)
        if optical_softness > 0.0:
            soft = _gaussian_blur_bchw(x, sigma=0.85)
            x = torch.lerp(x, soft, optical_softness)

        # Compute luminance (Rec.709)
        luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        L = (x * luma_w).sum(dim=1, keepdim=True)

        # 2. Filmic specular highlight roll-off + highlight desaturation (kills waxy/oily glare)
        if specular_rolloff > 0.0:
            knee = 0.60
            excess = ((L - knee) / (1.0 - knee)).clamp(0.0, 1.0)
            L_new = (L - specular_rolloff * 0.20 * (excess ** 1.5)).clamp(0.0, 1.0)
            scale = (L_new + 1e-5) / (L + 1e-5)
            x = (x * scale).clamp(0.0, 1.0)
            # Specular reflections in real photos are less saturated than base skin
            hl_desat = (specular_rolloff * 0.45 * (excess ** 1.25)).clamp(0.0, 0.75)
            x = torch.lerp(x, L_new.expand_as(x), hl_desat)
            L = (x * luma_w).sum(dim=1, keepdim=True)

        # 3. Natural global + warm-skin oil saturation suppression
        if desaturate > 0.0:
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            max_c = x.max(dim=1, keepdim=True).values
            min_c = x.min(dim=1, keepdim=True).values
            sat = (max_c - min_c) / (max_c + 1e-5)
            # Soft warm-skin indicator (R > G > B and moderately high saturation)
            warm_mask = ((r - g).clamp(0.0, 1.0) * 3.0).clamp(0.0, 1.0) * (
                ((g - b).clamp(0.0, 1.0) * 3.0).clamp(0.0, 1.0)
            ) * sat
            local_desat = (desaturate + warm_mask * (desaturate * 0.75)).clamp(0.0, 0.65)
            x = torch.lerp(x, L.expand_as(x), local_desat)

        # 4. Contrast relaxation + matte shadow lift (removes HDR AI pop / crushed blacks)
        if contrast_relax > 0.0:
            x = 0.48 + (x - 0.48) * (1.0 - contrast_relax)
        if matte_lift > 0.0:
            L_cur = (x * luma_w).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
            x = x + matte_lift * ((1.0 - L_cur) ** 2.2)
        x = x.clamp(0.0, 1.0)

        # 5. Clamped narrow-band DoG micro-texture (skin pores / hair / fabric without halos)
        if micro_texture > 0.0:
            L_tex = (x * luma_w).sum(dim=1, keepdim=True)
            detail = _gaussian_blur_bchw(L_tex, sigma=0.65) - _gaussian_blur_bchw(L_tex, sigma=1.9)
            # Soft clamp prevents bright/dark halos along strong edges
            detail = torch.tanh(detail * 14.0) / 14.0
            x = (x + micro_texture * detail).clamp(0.0, 1.0)

        # 6. Organic luminance-weighted CMOS / film sensor grain (applied on top of optics)
        if film_grain > 0.0 or chroma_grain > 0.0:
            B, _, H, W = x.shape
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) & 0xFFFFFFFF)

            L_g = (x * luma_w).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
            # Peaks in shadows/midtones, fades smoothly in bright highlights
            grain_weight = (4.0 * L_g * (1.0 - L_g)) * 0.68 + (1.0 - L_g) * 0.32

            if film_grain > 0.0:
                n_fine = torch.randn((B, 1, H, W), generator=gen, device=device, dtype=torch.float32)
                n_soft = _gaussian_blur_bchw(n_fine, sigma=0.75) * 1.45
                luma_noise = 0.62 * n_fine + 0.38 * n_soft
                x = x + (film_grain * grain_weight) * luma_noise

            if chroma_grain > 0.0:
                c_noise = torch.randn((B, 3, H, W), generator=gen, device=device, dtype=torch.float32)
                c_noise = c_noise - c_noise.mean(dim=1, keepdim=True)
                c_noise = _gaussian_blur_bchw(c_noise, sigma=0.9) * 1.5
                x = x + (chroma_grain * grain_weight) * c_noise

            x = x.clamp(0.0, 1.0)

        # 7. Final blend with original by strength
        if strength < 1.0:
            x = torch.lerp(bchw, x, strength)
        x = x.clamp(0.0, 1.0).permute(0, 2, 3, 1).to(device=out_device, dtype=orig_dtype)

        if has_alpha and alpha is not None:
            x = torch.cat([x, alpha.to(device=out_device, dtype=orig_dtype)], dim=-1)

        return io.NodeOutput(x)


class PhotoDeOilExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PhotoDeOil]


async def comfy_entrypoint() -> PhotoDeOilExtension:
    return PhotoDeOilExtension()

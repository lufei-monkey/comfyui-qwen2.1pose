
"""ComfyUI Custom Node: AutoPoseCanvasSize."""

from __future__ import annotations

import math
import torch

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io


class AutoPoseCanvasSize(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoPoseCanvasSize",
            display_name="自动计算姿势画布尺寸 / Auto Pose Canvas Size",
            category="image/transform",
            description="Computes 32-multiple width and height preserving the pose image's aspect ratio.",
            search_aliases=["pose size", "canvas size", "auto size", "自动尺寸"],
            inputs=[
                io.Image.Input("image"),
                io.Int.Input("target_area", default=1032192, min=262144, max=4194304, step=1024),
                io.Int.Input("multiple", default=32, min=8, max=128, step=8),
            ],
            outputs=[
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, image: torch.Tensor, target_area: int = 1032192, multiple: int = 32) -> io.NodeOutput:
        src_h = int(image.shape[1])
        src_w = int(image.shape[2])
        ratio = src_w / float(max(1, src_h))
        w = math.sqrt(float(target_area) * ratio)
        h = w / ratio
        w_out = max(multiple * 8, int(round(w / float(multiple))) * multiple)
        h_out = max(multiple * 8, int(round(h / float(multiple))) * multiple)
        return io.NodeOutput(w_out, h_out)


class LocalPosePromptExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [AutoPoseCanvasSize]


async def comfy_entrypoint() -> LocalPosePromptExtension:
    return LocalPosePromptExtension()


from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

from .photo_deoil_node import PhotoDeOil
from .pose_prompt_local_vlm_node import AutoPoseCanvasSize


class Qwen21PoseExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PhotoDeOil, AutoPoseCanvasSize]


async def comfy_entrypoint() -> Qwen21PoseExtension:
    return Qwen21PoseExtension()

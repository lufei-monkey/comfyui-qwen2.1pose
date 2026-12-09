"""ComfyUI Custom Nodes: LocalPosePromptVLM & AutoPoseCanvasSize

100% local, zero-online-API pose prompt recognition and canvas sizing for
Qwen-Image-2.1 3-image pose editing workflows:
  - AutoPoseCanvasSize: computes 32-multiple width/height matching the pose photo aspect ratio.
  - LocalPosePromptVLM: loads a local uncensored VLM (default: Huihui-Qwen3.8-27B-abliterated
    under ComfyUI/models/vlm/) via HuggingFace transformers, recognizes head positions,
    pose geometry, limbs, and scene from the pose photo, assembles the full Stage-2 prompt,
    and optionally unloads the VLM from VRAM immediately so diffusion runs with full memory.
"""

from __future__ import annotations

import gc
import math
import os
import re
from pathlib import Path
from typing_extensions import override

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import folder_paths
from comfy_api.latest import ComfyExtension, io

DEFAULT_PREFIX = "图1是男子，图2是女子，图3是姿势线稿。保持两人的脸和发型。"
DEFAULT_SUFFIX = (
    "双方完全裸体没有任何衣物，男女生殖器解剖结构准确清晰、尺寸比例自然真实、皮肤纹理细腻，"
    "结合与接触部位自然贴合完整可见；真实摄影照片，真实人类皮肤毛发质感，写实风格，柔和自然光线，"
    "人体解剖结构准确，无多余肢体，无异常肢体，自然身体贴合"
)

VLM_SYSTEM_PROMPT = (
    "你是精准的视觉空间与人体姿势标注专家。你必须先仔细辨认画面中谁在上/下、谁在左/右、"
    "每个人的头、躯干、手臂、大腿和小腿分别在什么位置，绝不能凭空臆测或套用固定模板。"
)
VLM_USER_PROMPT = (
    "请准确观察这张姿势参考图，用单段简洁中文描述画面中人物的真实空间关系和肢体姿势：\n"
    "1. 第一句必须明确指出画面中男性（图1）和女性（图2）两人的头部各自在画面的哪个方位"
    "（例如：画面左上方头部是图1男子，右上方头部是图2女子；若某人头部未入镜请写明头部未入镜），绝不能含糊写成“一人/另一人”；\n"
    "2. 明确两人的姿势类型（跨坐/仰卧/俯身/跪趴/坐姿/站立等）以及每条可见手臂和双腿的弯曲/伸展方向与支撑位置；\n"
    "3. 写清拍摄视角和场景；绝对不要描写人物的长相、五官、发色、发型，不要自相矛盾（如同时写近景和全身照）；\n"
    "4. 直接输出最终描述文本（130字以内），不要标题、编号、引号或换行。"
)

_CACHED_VLM: dict[str, object] = {"path": None, "model": None, "processor": None}


def _resolve_vlm_dir(model_dir: str) -> Path:
    p = Path(model_dir).expanduser()
    if p.is_absolute() and p.is_dir():
        return p
    vlm_root = Path(folder_paths.models_dir) / "vlm"
    cand = vlm_root / model_dir
    if cand.is_dir():
        return cand
    # Fallback to common local workspace location
    fallback = Path("/home/jovyan/sd-train/models") / model_dir
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(
        f"Local VLM model directory not found: checked '{cand}' and '{p}'. "
        f"Place the model under ComfyUI/models/vlm/{model_dir} or pass an absolute path."
    )


def _tensor_to_pil(image: torch.Tensor, max_side: int = 1024) -> Image.Image:
    arr = (image[0, :, :, :3].detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return pil


def _clean_vlm_output(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()
    text = text.strip("「」\"' \n\r\t")
    text = re.sub(r"\s+", " ", text)
    return text.rstrip("。；;，,")


def _unload_cached_vlm() -> None:
    if _CACHED_VLM["model"] is not None:
        del _CACHED_VLM["model"]
        _CACHED_VLM["model"] = None
    if _CACHED_VLM["processor"] is not None:
        del _CACHED_VLM["processor"]
        _CACHED_VLM["processor"] = None
    _CACHED_VLM["path"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


class LocalPosePromptVLM(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LocalPosePromptVLM",
            display_name="本地 VLM 姿势提示词识别 / Local Pose Prompt VLM",
            category="conditioning/prompt",
            description=(
                "Recognizes pose geometry and man/woman head positions from the raw pose photo "
                "using a 100% local uncensored VLM (no online API), outputting the full Stage-2 prompt."
            ),
            search_aliases=["pose prompt", "local vlm", "姿势识别", "自动提示词"],
            inputs=[
                io.Image.Input("image"),
                io.String.Input(
                    "model_dir",
                    default="Huihui-Qwen3.8-27B-abliterated",
                    multiline=False,
                    tooltip="Folder name under ComfyUI/models/vlm/ or absolute path to local VLM weights.",
                ),
                io.String.Input(
                    "override_prompt",
                    default="",
                    multiline=True,
                    tooltip="If non-empty, skips VLM inference and outputs this prompt directly.",
                ),
                io.String.Input(
                    "prompt_prefix",
                    default=DEFAULT_PREFIX,
                    multiline=True,
                ),
                io.String.Input(
                    "prompt_suffix",
                    default=DEFAULT_SUFFIX,
                    multiline=True,
                ),
                io.Int.Input("max_new_tokens", default=220, min=64, max=1024, step=16),
                io.Boolean.Input(
                    "unload_after_run",
                    default=True,
                    tooltip="Unload VLM from VRAM immediately after generating the prompt so diffusion has full VRAM.",
                ),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model_dir: str = "Huihui-Qwen3.8-27B-abliterated",
        override_prompt: str = "",
        prompt_prefix: str = DEFAULT_PREFIX,
        prompt_suffix: str = DEFAULT_SUFFIX,
        max_new_tokens: int = 220,
        unload_after_run: bool = True,
    ) -> io.NodeOutput:
        if override_prompt and override_prompt.strip():
            return io.NodeOutput(override_prompt.strip())

        from transformers import AutoModelForImageTextToText, AutoProcessor

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        resolved = _resolve_vlm_dir(model_dir)
        resolved_str = str(resolved)
        pil_img = _tensor_to_pil(image, max_side=1024)

        if _CACHED_VLM["path"] != resolved_str or _CACHED_VLM["model"] is None:
            _unload_cached_vlm()
            mm.unload_all_models()
            mm.soft_empty_cache()

            processor = AutoProcessor.from_pretrained(resolved_str, local_files_only=True, trust_remote_code=True)
            load_kwargs: dict[str, object] = {
                "dtype": torch.bfloat16,
                "local_files_only": True,
                "trust_remote_code": True,
            }
            try:
                import accelerate  # noqa: F401
                load_kwargs["device_map"] = "auto"
                model = AutoModelForImageTextToText.from_pretrained(resolved_str, **load_kwargs)
            except ImportError:
                model = AutoModelForImageTextToText.from_pretrained(resolved_str, **load_kwargs)
                model = model.to(mm.get_torch_device())
            model.eval()
            _CACHED_VLM["path"] = resolved_str
            _CACHED_VLM["model"] = model
            _CACHED_VLM["processor"] = processor

        model = _CACHED_VLM["model"]
        processor = _CACHED_VLM["processor"]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": VLM_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": VLM_USER_PROMPT},
                ],
            },
        ]

        try:
            text_input = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text_input = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = processor(text=[text_input], images=[pil_img], padding=True, return_tensors="pt")
        target_device = next(model.parameters()).device
        inputs = {k: (v.to(target_device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )

        in_len = inputs["input_ids"].shape[1]
        out_tokens = generated_ids[:, in_len:]
        raw_text = processor.batch_decode(out_tokens, skip_special_tokens=True)[0]
        desc = _clean_vlm_output(raw_text)

        del inputs, generated_ids, out_tokens
        if unload_after_run:
            _unload_cached_vlm()

        parts = []
        if prompt_prefix and prompt_prefix.strip():
            parts.append(prompt_prefix.strip())
        if desc:
            parts.append(desc)
        if prompt_suffix and prompt_suffix.strip():
            parts.append(prompt_suffix.strip())
        final_prompt = "；".join(parts) if len(parts) > 1 else "".join(parts)
        # Keep natural Chinese sentence flow after prefix ending with 。
        if prompt_prefix and prompt_prefix.strip().endswith("。") and desc:
            final_prompt = f"{prompt_prefix.strip()}{desc}"
            if prompt_suffix and prompt_suffix.strip():
                final_prompt = f"{final_prompt}；{prompt_suffix.strip()}"

        print(f"[LocalPosePromptVLM] {final_prompt}", flush=True)
        return io.NodeOutput(final_prompt)


class LocalPosePromptExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [AutoPoseCanvasSize, LocalPosePromptVLM]


async def comfy_entrypoint() -> LocalPosePromptExtension:
    return LocalPosePromptExtension()

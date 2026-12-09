# ComfyUI 部署清单

仅需 **2 个自定义节点 + 8 个本地模型** 即可离线运行完整工作流（图1 + 图2 + 姿势图 → 本地 VLM 自动识图 + 自动算尺寸 + Turbo 抽线稿 + 三 LoRA 生成 + 去油输出）。

## 1. 部署本地文件
1. 复制自定义节点到 `ComfyUI/custom_nodes/` 后重启 ComfyUI：
   - `photo_deoil_node.py` → `ComfyUI/custom_nodes/photo_deoil_node.py`（真实感去油）
   - `pose_prompt_local_vlm_node.py` → `ComfyUI/custom_nodes/pose_prompt_local_vlm_node.py`（本地 VLM 姿势识别 + 自动画布尺寸）
2. Web UI 导入：`qwen21_3img_pose_edit_end2end_workflow.json`
3. API 调用（`POST /prompt`）：`qwen21_3img_pose_edit_end2end_workflow_api.json`
   - **唯一必须传入的 3 个字段**（先经 `/upload/image` 上传）：
     - `6.inputs.image`：图1 男子参考图
     - `7.inputs.image`：图2 女子参考图
     - `16.inputs.image`：原始姿势参考图
   - 可选：`12.inputs.seed`（随机种子）、`25.inputs.strength`（去油强度，默认 `0.85`）、`26.inputs.override_prompt`（非空时跳过 VLM 直接用指定提示词）

## 2. 下载必须模型（共 8 个，全本地）

| 目标路径（相对于 `ComfyUI/`） | 下载地址 |
| --- | --- |
| `models/diffusion_models/qwen_image_2.1_bf16.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_bf16.safetensors` |
| `models/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors` |
| `models/text_encoders/qwen3vl_8b_int8_convrot.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors` |
| `models/vae/qwen_image_2.1_vae_bf16.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors` |
| `models/loras/qwen21_multipose_lora.safetensors` | `https://drive.google.com/file/d/131zNeyZY011gw9WvgclfWaDqbg5ao-2u/view?usp=sharing` |
| `models/loras/nsfw_image_edit_v3.safetensors` | `https://huggingface.co/wingbrother/MySelectedDiffusions/resolve/main/lora/qw21/NSFW_NSFW-Image-Edit-V3.safetensors` |
| `models/loras/rh_aio_nsfw_edit.safetensors` | `https://huggingface.co/RunningHubAI/rh-qwen-image-2.1-aio-nsfw-lora/resolve/main/Qwen-Image-2.1%20NSFW%20Image%20Edit.safetensors` |
| `models/vlm/Huihui-Qwen3.8-27B-abliterated/`（目录） | `https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated` |

## 3. 一键下载命令

```bash
COMFYUI_DIR=/path/to/ComfyUI
mkdir -p "$COMFYUI_DIR/models"/{diffusion_models,text_encoders,vae,loras,vlm} "$COMFYUI_DIR/custom_nodes"

curl -L -C - -o "$COMFYUI_DIR/models/diffusion_models/qwen_image_2.1_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_bf16.safetensors"
curl -L -C - -o "$COMFYUI_DIR/models/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors"
curl -L -C - -o "$COMFYUI_DIR/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors" \
  "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
curl -L -C - -o "$COMFYUI_DIR/models/vae/qwen_image_2.1_vae_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors"
curl -L -C - -o "$COMFYUI_DIR/models/loras/nsfw_image_edit_v3.safetensors" \
  "https://huggingface.co/wingbrother/MySelectedDiffusions/resolve/main/lora/qw21/NSFW_NSFW-Image-Edit-V3.safetensors"
curl -L -C - -o "$COMFYUI_DIR/models/loras/rh_aio_nsfw_edit.safetensors" \
  "https://huggingface.co/RunningHubAI/rh-qwen-image-2.1-aio-nsfw-lora/resolve/main/Qwen-Image-2.1%20NSFW%20Image%20Edit.safetensors"

# 自训 LoRA（需 pip install gdown）
gdown "https://drive.google.com/uc?id=131zNeyZY011gw9WvgclfWaDqbg5ao-2u" \
  -O "$COMFYUI_DIR/models/loras/qwen21_multipose_lora.safetensors"

# 本地无审查 VLM（需 pip install huggingface_hub；需 transformers >= 5.8）
hf download huihui-ai/Huihui-Qwen3.8-27B-abliterated \
  --local-dir "$COMFYUI_DIR/models/vlm/Huihui-Qwen3.8-27B-abliterated"
```

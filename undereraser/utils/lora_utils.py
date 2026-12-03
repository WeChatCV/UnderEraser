from collections import defaultdict

import torch
from safetensors.torch import load_file


def merge_lora(
    pipeline,
    lora_path,
    multiplier,
    device="cpu",
    dtype=torch.float32,
    state_dict=None,
    transformer_only=False,
    sub_transformer_name="transformer",
):
    lora_prefix_transformer = "lora_unet"
    lora_prefix_text_encoder = "lora_te"
    if state_dict is None:
        state_dict = load_file(lora_path)

    updates = defaultdict(dict)
    for key, value in state_dict.items():
        if "diffusion_model" in key:
            key = key.replace("diffusion_model.", "lora_unet__")
            key = key.replace("blocks.", "blocks_")
            key = key.replace(".self_attn.", "_self_attn_")
            key = key.replace(".cross_attn.", "_cross_attn_")
            key = key.replace(".ffn.", "_ffn_")
        if "lora_A" in key or "lora_B" in key:
            key = "lora_unet__" + key
            key = key.replace("blocks.", "blocks_")
            key = key.replace(".self_attn.", "_self_attn_")
            key = key.replace(".cross_attn.", "_cross_attn_")
            key = key.replace(".ffn.", "_ffn_")
            key = key.replace(".lora_A.", ".lora_down.")
            key = key.replace(".lora_B.", ".lora_up.")
        layer, element = key.split(".", 1)
        updates[layer][element] = value

    sequential_cpu_offload = pipeline.transformer.device == torch.device(type="meta")
    if sequential_cpu_offload:
        pipeline.remove_all_hooks()
        offload_device = pipeline._offload_device

    for layer, elements in updates.items():
        if "lora_te" in layer:
            if transformer_only:
                continue
            layer_infos = layer.split(lora_prefix_text_encoder + "_")[-1].split("_")
            current_layer = pipeline.text_encoder
        else:
            layer_infos = layer.split(lora_prefix_transformer + "_")[-1].split("_")
            current_layer = getattr(pipeline, sub_transformer_name)

        try:
            current_layer = current_layer.__getattr__("_".join(layer_infos[1:]))
        except Exception:
            temporary_name = layer_infos.pop(0)
            try:
                while len(layer_infos) > -1:
                    try:
                        current_layer = current_layer.__getattr__(temporary_name + "_" + "_".join(layer_infos))
                        break
                    except Exception:
                        try:
                            current_layer = current_layer.__getattr__(temporary_name)
                            if layer_infos:
                                temporary_name = layer_infos.pop(0)
                            else:
                                break
                        except Exception:
                            if temporary_name:
                                temporary_name += "_" + layer_infos.pop(0)
                            else:
                                temporary_name = layer_infos.pop(0)
            except Exception:
                if "lora_te" in layer:
                    if transformer_only:
                        continue
                    layer_infos = layer.split(lora_prefix_text_encoder + "_")[-1].split("_")
                    current_layer = pipeline.text_encoder
                else:
                    layer_infos = layer.split(lora_prefix_transformer + "_")[-1].split("_")
                    current_layer = getattr(pipeline, sub_transformer_name)

                start_index = 0 if layer_infos and layer_infos[0] else 1
                end_index = len(layer_infos)
                failed = not layer_infos
                while start_index < len(layer_infos):
                    try:
                        if start_index >= end_index:
                            failed = True
                            break
                        current_layer = current_layer.__getattr__("_".join(layer_infos[start_index:end_index]))
                        start_index = end_index
                        end_index = len(layer_infos)
                    except Exception:
                        end_index -= 1
                if failed:
                    continue

        original_dtype = current_layer.weight.data.dtype
        original_device = current_layer.weight.data.device
        current_layer = current_layer.to(device, dtype)
        weight_up = elements["lora_up.weight"].to(device, dtype)
        weight_down = elements["lora_down.weight"].to(device, dtype)
        alpha = elements["alpha"].item() / weight_up.shape[1] if "alpha" in elements else 1.0

        if weight_up.ndim == 4:
            delta = torch.mm(weight_up.squeeze(3).squeeze(2), weight_down.squeeze(3).squeeze(2))
            current_layer.weight.data += multiplier * alpha * delta.unsqueeze(2).unsqueeze(3)
        else:
            current_layer.weight.data += multiplier * alpha * torch.mm(weight_up, weight_down)
        current_layer.to(original_device, original_dtype)

    if sequential_cpu_offload:
        pipeline.enable_sequential_cpu_offload(device=offload_device)
    return pipeline

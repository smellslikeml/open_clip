#!/usr/bin/env python
"""Convert LiheYoung/SigLIP-HD (transformers format, vision-only fine-tune of
SigLIP2-so400m/16-512) into an open_clip checkpoint for the existing
ViT-SO400M-16-SigLIP2-512 architecture.

The text tower, logit scale/bias and tokenizer are inherited unchanged from the
base SigLIP2 open_clip checkpoint; only the vision tower weights are replaced
with the SigLIP-HD fine-tuned weights.

Usage:
    python tools/convert_siglip_hd.py --out siglip_hd_openclip.safetensors

Requires: timm, safetensors, huggingface_hub; network for two HF downloads.
"""
import argparse

import torch
from safetensors.torch import load_file, save_file

BASE_HUB = "timm/ViT-SO400M-16-SigLIP2-512"
BASE_FILE = "open_clip_model.safetensors"
HD_HUB = "LiheYoung/SigLIP-HD"


def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


def convert_hd_vision_to_timm(hd_state: dict) -> dict:
    """LiheYoung/SigLIP-HD transformers names -> timm vit_so400m names.

    Explicit map (timm's checkpoint_filter_fn does not remap this layout):
      embeddings.patch_embedding        -> patch_embed.proj
      embeddings.position_embedding     -> pos_embed (unsqueeze batch dim)
      encoder.layers.N.layer_norm1/2    -> blocks.N.norm1/2
      encoder.layers.N.self_attn.{q,k,v}_proj -> blocks.N.attn.qkv (concat)
      encoder.layers.N.self_attn.out_proj -> blocks.N.attn.proj
      encoder.layers.N.mlp.fc1/fc2      -> blocks.N.mlp.fc1/fc2
      post_layernorm                    -> norm
      head.attention.in_proj [q;k;v]    -> attn_pool.q + attn_pool.kv [k;v]
      head.attention.out_proj           -> attn_pool.proj
      head.layernorm                    -> attn_pool.norm
      head.mlp.fc1/fc2                  -> attn_pool.mlp.fc1/fc2
      head.probe                        -> attn_pool.latent
    """
    import timm

    vm = {k[len("vision_model."):]: v for k, v in hd_state.items() if k.startswith("vision_model.")}
    if not vm:
        raise ValueError("no vision_model.* keys in the SigLIP-HD checkpoint")

    out: dict = {}
    out["patch_embed.proj.weight"] = vm["embeddings.patch_embedding.weight"]
    out["patch_embed.proj.bias"] = vm["embeddings.patch_embedding.bias"]
    out["pos_embed"] = vm["embeddings.position_embedding.weight"].unsqueeze(0)

    n_blocks = 1 + max(
        int(k.split(".")[2]) for k in vm if k.startswith("encoder.layers.")
    )
    for i in range(n_blocks):
        p = f"encoder.layers.{i}."
        t = f"blocks.{i}."
        out[t + "norm1.weight"] = vm[p + "layer_norm1.weight"]
        out[t + "norm1.bias"] = vm[p + "layer_norm1.bias"]
        out[t + "norm2.weight"] = vm[p + "layer_norm2.weight"]
        out[t + "norm2.bias"] = vm[p + "layer_norm2.bias"]
        qkv = [
            vm.get(p + f"self_attn.{name}_proj.weight")
            for name in ("q", "k", "v")
        ]
        if all(w is not None for w in qkv):
            out[t + "attn.qkv.weight"] = torch.cat(qkv, dim=0)
            biases = [vm.get(p + f"self_attn.{name}_proj.bias") for name in ("q", "k", "v")]
            if all(b is not None for b in biases):
                out[t + "attn.qkv.bias"] = torch.cat(biases, dim=0)
        out[t + "attn.proj.weight"] = vm[p + "self_attn.out_proj.weight"]
        out[t + "attn.proj.bias"] = vm[p + "self_attn.out_proj.bias"]
        out[t + "mlp.fc1.weight"] = vm[p + "mlp.fc1.weight"]
        out[t + "mlp.fc1.bias"] = vm[p + "mlp.fc1.bias"]
        out[t + "mlp.fc2.weight"] = vm[p + "mlp.fc2.weight"]
        out[t + "mlp.fc2.bias"] = vm[p + "mlp.fc2.bias"]

    out["norm.weight"] = vm["post_layernorm.weight"]
    out["norm.bias"] = vm["post_layernorm.bias"]

    in_proj = vm["head.attention.in_proj_weight"]
    c = in_proj.shape[1]
    out["attn_pool.q.weight"] = in_proj[:c]
    out["attn_pool.kv.weight"] = in_proj[c:]
    in_bias = vm["head.attention.in_proj_bias"]
    out["attn_pool.q.bias"] = in_bias[:c]
    out["attn_pool.kv.bias"] = in_bias[c:]
    out["attn_pool.proj.weight"] = vm["head.attention.out_proj.weight"]
    out["attn_pool.proj.bias"] = vm["head.attention.out_proj.bias"]
    out["attn_pool.norm.weight"] = vm["head.layernorm.weight"]
    out["attn_pool.norm.bias"] = vm["head.layernorm.bias"]
    out["attn_pool.mlp.fc1.weight"] = vm["head.mlp.fc1.weight"]
    out["attn_pool.mlp.fc1.bias"] = vm["head.mlp.fc1.bias"]
    out["attn_pool.mlp.fc2.weight"] = vm["head.mlp.fc2.weight"]
    out["attn_pool.mlp.fc2.bias"] = vm["head.mlp.fc2.bias"]
    out["attn_pool.latent"] = vm["head.probe"]

    # verify: every produced key must exist in the timm model with matching shape
    model = timm.create_model("vit_so400m_patch16_siglip_512", pretrained=False)
    msd = model.state_dict()
    bad = [k for k, v in out.items() if k not in msd or tuple(msd[k].shape) != tuple(v.shape)]
    if bad:
        raise ValueError(f"remap produced invalid keys: {bad[:8]}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="output safetensors path (open_clip format)")
    args = parser.parse_args()

    hd_path = _download(HD_HUB, "model.safetensors")
    base_path = _download(BASE_HUB, BASE_FILE)

    hd_state = load_file(hd_path)
    base = load_file(base_path)

    timm_vision = convert_hd_vision_to_timm(hd_state)

    # open_clip timm-backed towers store the timm weights under `visual.trunk.`
    visual_prefix = "visual.trunk."
    assert any(k.startswith(visual_prefix) for k in base), "base checkpoint has no visual.trunk.* keys"

    out = {k: v for k, v in base.items() if not k.startswith(visual_prefix)}
    replaced = 0
    for k, v in timm_vision.items():
        if isinstance(v, torch.Tensor):
            out[visual_prefix + k] = v
            replaced += 1
    print(f"vision tensors written: {replaced}; kept from base: {len(out) - replaced}")
    save_file(out, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

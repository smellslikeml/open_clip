"""SigLIP-HD conversion oracle (draft-phase; requires network + checkpoints).

Builds the open_clip ViT-SO400M-16-SigLIP2-512-HD model with locally converted
weights (tools/convert_siglip_hd.py), loads the source LiheYoung/SigLIP-HD
vision tower via transformers, and checks image-embedding parity on a fixed
image. The text tower is inherited from base SigLIP2, so only the vision side
is compared.

Skips automatically when the converted checkpoint is not present.
"""

import os

import numpy as np
import pytest
import torch

torch.manual_seed(0)

CONFIG = "ViT-SO400M-16-SigLIP2-512-HD"
CONVERTED = os.environ.get("SIGLIP_HD_OPENCLIP_CKPT", "/tmp/siglip_hd_openclip.safetensors")
HD_HUB = "LiheYoung/SigLIP-HD"

pytestmark = pytest.mark.skipif(not os.path.exists(CONVERTED), reason="converted checkpoint not built")


def test_config_resolves():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(CONFIG, pretrained=None)
    assert model.visual is not None
    del model


def test_vision_embedding_parity():
    from PIL import Image

    import open_clip
    from transformers import AutoModel

    state = torch.load(CONVERTED, map_location="cpu") if CONVERTED.endswith((".pt", ".pth")) else None
    if state is None:
        from safetensors.torch import load_file
        state = load_file(CONVERTED)

    model = open_clip.create_model_and_transforms(CONFIG, pretrained=None)[0]
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state  # free the ~4.5 GB checkpoint dict before loading the reference tower
    import gc
    gc.collect()
    # the timm-backed tower may register buffers absent from the checkpoint
    real_missing = [k for k in missing if "pos_embed" not in k]
    assert not [k for k in real_missing if k.startswith("visual.")], f"missing visual keys: {real_missing[:8]}"
    assert not unexpected, f"unexpected keys: {unexpected[:8]}"
    model = model.eval()

    from transformers import SiglipVisionModel
    ref = SiglipVisionModel.from_pretrained(HD_HUB).eval()

    rng = np.random.RandomState(0)
    img = rng.randint(0, 256, size=(512, 512, 3), dtype=np.uint8)
    pil = Image.fromarray(img, mode="RGB")

    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(HD_HUB)
    # Same-input oracle: feed BOTH towers the identical HF-processed tensor
    # (mean/std 0.5). open_clip's default transform for this config normalizes
    # differently; aligning the HD config's preprocess with the SigLIP2
    # processor is tracked as an open item for the PR phase.
    x_oc = proc(images=pil, return_tensors="pt")["pixel_values"]
    x_ref = x_oc

    with torch.no_grad():
        feats_oc = model.encode_image(x_oc)
        feats_oc = feats_oc / feats_oc.norm(dim=-1, keepdim=True)
        out_ref = ref(pixel_values=x_ref).pooler_output
        feats_ref = out_ref / out_ref.norm(dim=-1, keepdim=True)

    cos = float((feats_oc * feats_ref).sum())
    assert cos > 0.9999, f"vision embedding parity too low: cosine={cos}"
    max_diff = float((feats_oc - feats_ref).abs().max())
    assert max_diff < 1e-3, f"max abs diff {max_diff}"

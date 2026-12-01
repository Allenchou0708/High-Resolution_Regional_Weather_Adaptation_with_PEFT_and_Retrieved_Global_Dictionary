"""Shared LoRA merge helpers for k-means init and EncoderVQ_trainer."""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model


def is_backbone_layer_lora_checkpoint(state_dict: dict) -> bool:
    return any(
        "lora_" in k and "backbone." in k and "base_model.model" in k
        for k in state_dict.keys()
    )


def is_global_lora_checkpoint(state_dict: dict) -> bool:
    return any("lora_" in k or "lora_A" in k or "lora_B" in k for k in state_dict.keys())


def resolve_lora_hparams(checkpoint: dict | None, r: int | None, alpha: int | None) -> tuple[int, int]:
    if checkpoint is not None and isinstance(checkpoint, dict) and checkpoint.get("peft_config") is not None:
        peft_cfg = checkpoint["peft_config"]
        r = getattr(peft_cfg, "r", r) or r
        alpha = getattr(peft_cfg, "lora_alpha", alpha) or alpha
    if r is None or alpha is None:
        raise ValueError(
            "LoRA merge requires r and lora_alpha, or a checkpoint that stores peft_config."
        )
    return int(r), int(alpha)


def apply_backbone_layer_lora(
    model,
    *,
    unfreeze_perceiver_decoder: bool = False,
    r: int = 128,
    lora_alpha: int = 256,
):
    common_kwargs = dict(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        inference_mode=False,
    )
    # PEFT compatibility: older versions (e.g. 0.7.0) don't support `use_rslora`.
    try:
        encoder_lora = LoraConfig(
            target_modules=["qkv", "proj"],
            layers_pattern="encoder_layers",
            use_rslora=True,
            **common_kwargs,
        )
        decoder_lora = LoraConfig(
            target_modules=["qkv", "proj", "fc1", "fc2", "lin1", "lin2"],
            layers_pattern="decoder_layers",
            use_rslora=True,
            **common_kwargs,
        )
    except TypeError as e:
        if "use_rslora" not in str(e):
            raise
        encoder_lora = LoraConfig(
            target_modules=["qkv", "proj"],
            layers_pattern="encoder_layers",
            **common_kwargs,
        )
        decoder_lora = LoraConfig(
            target_modules=["qkv", "proj", "fc1", "fc2", "lin1", "lin2"],
            layers_pattern="decoder_layers",
            **common_kwargs,
        )

    for i, layer in enumerate(model.backbone.encoder_layers):
        model.backbone.encoder_layers[i] = get_peft_model(layer, encoder_lora)

    for i, layer in enumerate(model.backbone.decoder_layers):
        model.backbone.decoder_layers[i] = get_peft_model(layer, decoder_lora)

    if unfreeze_perceiver_decoder:
        _ = sum(p.numel() for p in model.decoder.parameters())

    return model


def merge_backbone_layer_lora_adapters(model):
    for i, layer in enumerate(model.backbone.encoder_layers):
        if hasattr(layer, "merge_and_unload"):
            model.backbone.encoder_layers[i] = layer.merge_and_unload()
    for i, layer in enumerate(model.backbone.decoder_layers):
        if hasattr(layer, "merge_and_unload"):
            model.backbone.decoder_layers[i] = layer.merge_and_unload()
    return model


def merge_lora_checkpoint_into_model(
    model,
    lora_checkpoint_path: str,
    *,
    lora_peft_method: str = "lora_full_dec",
    r: int | None = 128,
    lora_alpha: int | None = 256,
    peft_config=None,
) -> dict:
    """Merge a LoRA checkpoint into *model* (in-place). Returns loaded checkpoint dict."""
    # Compatibility: older PEFT may not have `LoraRuntimeConfig`, causing pickle load to fail.
    try:
        ckpt = torch.load(lora_checkpoint_path, map_location="cpu", weights_only=False)
    except AttributeError as e:
        if "LoraRuntimeConfig" not in str(e):
            raise
        from dataclasses import dataclass
        import peft.tuners.lora.config as lora_config

        if not hasattr(lora_config, "LoraRuntimeConfig"):

            @dataclass
            class LoraRuntimeConfig:
                ephemeral_gpu_offload: bool = False

            lora_config.LoraRuntimeConfig = LoraRuntimeConfig

        ckpt = torch.load(lora_checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    if not isinstance(state_dict, dict):
        raise ValueError("LoRA checkpoint must contain model_state_dict")

    layer_lora = is_backbone_layer_lora_checkpoint(state_dict)
    global_lora = is_global_lora_checkpoint(state_dict)

    if layer_lora:
        method = (lora_peft_method or "lora_full_dec").lower()
        if method not in ("lora_full_dec", "lora_bb_dec"):
            method = "lora_full_dec"
        unfreeze_decoder = method == "lora_full_dec"
        r, alpha = resolve_lora_hparams(ckpt, r, lora_alpha)
        apply_backbone_layer_lora(
            model,
            unfreeze_perceiver_decoder=unfreeze_decoder,
            r=r,
            lora_alpha=alpha,
        )
        model.load_state_dict(state_dict, strict=False)
        merge_backbone_layer_lora_adapters(model)
    elif global_lora and peft_config is not None:
        model = get_peft_model(model, peft_config)
        model.load_state_dict(state_dict, strict=False)
        if hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
    else:
        model.load_state_dict(state_dict, strict=False)

    return ckpt


def lora_tag_from_path(lora_checkpoint_path: str | None) -> str:
    if not lora_checkpoint_path:
        return "no_lora"
    stem = lora_checkpoint_path.rstrip("/").split("/")[-1]
    for ext in (".pth", ".pt", ".ckpt"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    return stem.replace(" ", "_")

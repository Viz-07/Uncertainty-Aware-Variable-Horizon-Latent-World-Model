from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .encoder import CrossAttentionPooler, PatchLatentEncoder

VJEPA2_1_MODELS: dict[str, tuple[str, str]] = {
    "base": ("vjepa2_1_vit_base_384", "ema_encoder"),
    "large": ("vjepa2_1_vit_large_384", "ema_encoder"),
    "giant": ("vjepa2_1_vit_giant_384", "target_encoder"),
    "gigantic": ("vjepa2_1_vit_gigantic_384", "target_encoder"),
}


class VJEPA2_1Backbone(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        image_size: int = 384,
        embed_dim: int | None = None,
        patch_size: int | None = None,
    ) -> None:
        super().__init__()
        if image_size < 1:
            raise ValueError("image_size must be positive")
        self.encoder = encoder
        self.image_size = image_size
        self.embed_dim = embed_dim or int(encoder.embed_dim)
        self.patch_size = patch_size or int(encoder.patch_size)
        self.expected_patch_tokens = (image_size // self.patch_size) ** 2
        if image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        encoder_parameter = next(self.encoder.parameters(), None)
        buffer_device = encoder_parameter.device if encoder_parameter is not None else None
        buffer_dtype = encoder_parameter.dtype if encoder_parameter is not None else None
        self.register_buffer(
            "image_mean",
            torch.tensor(
                (0.485, 0.456, 0.406),
                device=buffer_device,
                dtype=buffer_dtype,
            ).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor(
                (0.229, 0.224, 0.225),
                device=buffer_device,
                dtype=buffer_dtype,
            ).view(1, 3, 1, 1),
        )
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True) -> VJEPA2_1Backbone:
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [B, 3, H, W]")
        images = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        height, width = images.shape[-2:]
        short_side = int(self.image_size * 256 / 224)
        if height <= width:
            resized_height = short_side
            resized_width = round(width * short_side / height)
        else:
            resized_width = short_side
            resized_height = round(height * short_side / width)
        images = F.interpolate(
            images,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        top = (resized_height - self.image_size) // 2
        left = (resized_width - self.image_size) // 2
        images = images[
            :,
            :,
            top : top + self.image_size,
            left : left + self.image_size,
        ]
        images = (images - self.image_mean) / self.image_std
        encoder_parameter = next(self.encoder.parameters(), None)
        if encoder_parameter is not None:
            images = images.to(dtype=encoder_parameter.dtype)
        if encoder_parameter is not None and encoder_parameter.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            with torch.autocast(
                device_type=encoder_parameter.device.type,
                dtype=encoder_parameter.dtype,
            ):
                patch_tokens = self.encoder(images.unsqueeze(2))
        else:
            patch_tokens = self.encoder(images.unsqueeze(2))
        if not isinstance(patch_tokens, Tensor) or patch_tokens.ndim != 3:
            raise ValueError("V-JEPA 2.1 encoder must return [B, L, D] patch tokens")
        if patch_tokens.shape != (
            images.shape[0],
            self.expected_patch_tokens,
            self.embed_dim,
        ):
            raise ValueError(
                "V-JEPA 2.1 encoder returned an unexpected patch-token shape: "
                f"{tuple(patch_tokens.shape)}"
            )
        if encoder_parameter is not None:
            patch_tokens = patch_tokens.to(dtype=encoder_parameter.dtype)
        return patch_tokens


def _clean_encoder_key(key: str) -> str:
    return key.replace("module.", "").replace("backbone.", "")


def load_vjepa2_1_backbone(
    model_name: str = "large",
    *,
    checkpoint: str | Path | None = None,
    checkpoint_key: str | None = None,
    repo_or_dir: str | Path = "facebookresearch/vjepa2",
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    image_size: int = 384,
) -> VJEPA2_1Backbone:
    """Load official V-JEPA 2.1 weights without implicit checkpoint downloads."""
    name = model_name.removeprefix("vjepa2_1_vit_").removesuffix("_384")
    if name not in VJEPA2_1_MODELS:
        choices = ", ".join(VJEPA2_1_MODELS)
        raise ValueError(f"unknown V-JEPA 2.1 model '{model_name}'; choose from {choices}")
    if checkpoint is None:
        raise ValueError("a local V-JEPA 2.1 checkpoint is required")
    entry_point, default_checkpoint_key = VJEPA2_1_MODELS[name]
    repository = Path(repo_or_dir).expanduser()
    source = "local" if repository.exists() else "github"
    loaded = torch.hub.load(
        str(repository),
        entry_point,
        source=source,
        pretrained=False,
    )
    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError("official V-JEPA 2.1 entry point must return (encoder, predictor)")
    encoder, predictor = loaded
    if not isinstance(encoder, nn.Module):
        raise TypeError("official V-JEPA 2.1 entry point returned an invalid encoder")
    del predictor

    if checkpoint is not None:
        payload = torch.load(
            Path(checkpoint),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if not isinstance(payload, Mapping):
            raise ValueError("V-JEPA 2.1 checkpoint must contain a state mapping")
        key = checkpoint_key or default_checkpoint_key
        state_dict = payload.get(key)
        if state_dict is None:
            state_dict = payload
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"checkpoint key '{key}' does not contain a state mapping")
        encoder.load_state_dict(
            {_clean_encoder_key(key): value for key, value in state_dict.items()},
            strict=True,
        )
        del payload, state_dict

    encoder.to(device=device, dtype=dtype)
    encoder.eval()
    return VJEPA2_1Backbone(
        encoder,
        image_size=image_size,
        embed_dim=int(encoder.embed_dim),
        patch_size=int(encoder.patch_size),
    )


def make_vjepa2_1_latent_encoder(
    backbone: VJEPA2_1Backbone,
    *,
    latent_tokens: int = 16,
    model_dim: int = 384,
    pooler_heads: int = 8,
    pooler_layers: int = 2,
) -> PatchLatentEncoder:
    pooler = CrossAttentionPooler(
        latent_tokens=latent_tokens,
        model_dim=model_dim,
        heads=pooler_heads,
        layers=pooler_layers,
        input_dim=backbone.embed_dim,
    )
    return PatchLatentEncoder(backbone, pooler)


def load_vjepa2_1_latent_encoder(
    model_name: str = "large",
    *,
    checkpoint: str | Path,
    pooler_checkpoint: str | Path,
    latent_tokens: int = 16,
    model_dim: int = 384,
    pooler_heads: int = 8,
    pooler_layers: int = 2,
    repo_or_dir: str | Path = "facebookresearch/vjepa2",
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    image_size: int = 384,
) -> PatchLatentEncoder:
    backbone = load_vjepa2_1_backbone(
        model_name,
        checkpoint=checkpoint,
        repo_or_dir=repo_or_dir,
        device=device,
        dtype=dtype,
        image_size=image_size,
    )
    pooler = CrossAttentionPooler(
        latent_tokens=latent_tokens,
        model_dim=model_dim,
        heads=pooler_heads,
        layers=pooler_layers,
        input_dim=backbone.embed_dim,
    ).to(device=device, dtype=dtype)
    load_checkpoint(pooler_checkpoint, model=pooler, device=device)
    return PatchLatentEncoder(backbone, pooler).to(device).eval()

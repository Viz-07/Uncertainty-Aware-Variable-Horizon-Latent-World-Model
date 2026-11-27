import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from worldmodels.checkpoint import save_checkpoint
from worldmodels.encoder import CrossAttentionPooler
from worldmodels.vjepa import (
    VJEPA2_1Backbone,
    load_vjepa2_1_backbone,
    load_vjepa2_1_latent_encoder,
    make_vjepa2_1_latent_encoder,
)


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_dim = 4
        self.patch_size = 2
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.input_shape = None
        self.saw_autocast = False

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        self.input_shape = tuple(videos.shape)
        self.saw_autocast = torch.is_autocast_enabled(videos.device.type)
        values = videos.float().mean(dim=(1, 2, 3, 4)) * self.weight
        return values[:, None, None].expand(-1, 4, 4)


class VJEPA2Tests(unittest.TestCase):
    def test_backbone_preprocesses_images_and_returns_patch_tokens(self) -> None:
        encoder = TinyEncoder()
        backbone = VJEPA2_1Backbone(encoder, image_size=4)
        backbone.train()
        self.assertFalse(encoder.training)
        self.assertFalse(encoder.weight.requires_grad)
        output = backbone(torch.full((2, 3, 8, 6), 255, dtype=torch.uint8))
        self.assertEqual(output.shape, (2, 4, 4))
        self.assertEqual(encoder.input_shape, (2, 3, 1, 4, 4))
        self.assertTrue(torch.isfinite(output).all())

    def test_backbone_rejects_unexpected_official_output(self) -> None:
        encoder = TinyEncoder()
        encoder.embed_dim = 8
        backbone = VJEPA2_1Backbone(encoder, image_size=4)
        with self.assertRaisesRegex(ValueError, "unexpected patch-token shape"):
            backbone(torch.zeros(1, 3, 4, 4))

    def test_backbone_buffers_follow_encoder_device_and_dtype(self) -> None:
        encoder = TinyEncoder().to(dtype=torch.float64)
        backbone = VJEPA2_1Backbone(encoder, image_size=4)
        self.assertEqual(backbone.image_mean.device, encoder.weight.device)
        self.assertEqual(backbone.image_std.device, encoder.weight.device)
        self.assertEqual(backbone.image_mean.dtype, encoder.weight.dtype)
        self.assertEqual(backbone.image_std.dtype, encoder.weight.dtype)
        output = backbone(torch.zeros(1, 3, 4, 4, dtype=torch.float64))
        self.assertEqual(output.dtype, torch.float64)
        self.assertTrue(torch.isfinite(output).all())

    def test_backbone_uses_matching_autocast_for_low_precision_encoder(self) -> None:
        encoder = TinyEncoder().to(dtype=torch.bfloat16)
        backbone = VJEPA2_1Backbone(encoder, image_size=4)
        output = backbone(torch.zeros(1, 3, 4, 4, dtype=torch.bfloat16))
        self.assertTrue(encoder.saw_autocast)
        self.assertEqual(output.dtype, torch.bfloat16)

    def test_loader_uses_local_checkpoint_and_strict_encoder_key(self) -> None:
        encoder = TinyEncoder()
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "repository"
            repository.mkdir()
            checkpoint = Path(directory) / "vjepa.pt"
            torch.save(
                {
                    "ema_encoder": {
                        "module.backbone.weight": torch.tensor(3.0),
                    },
                    "predictor": {"unused": torch.tensor(0.0)},
                },
                checkpoint,
            )
            with patch(
                "worldmodels.vjepa.torch.hub.load",
                return_value=(encoder, nn.Linear(1, 1)),
            ) as hub_load:
                backbone = load_vjepa2_1_backbone(
                    "vjepa2_1_vit_large_384",
                    checkpoint=checkpoint,
                    repo_or_dir=repository,
                    image_size=4,
                )
            self.assertEqual(hub_load.call_args.kwargs["pretrained"], False)
            self.assertEqual(hub_load.call_args.kwargs["source"], "local")
            self.assertEqual(encoder.weight.item(), 3.0)
            self.assertFalse(encoder.weight.requires_grad)
            self.assertEqual(backbone.encoder, encoder)

    def test_raw_encoder_state_mapping_is_supported(self) -> None:
        encoder = TinyEncoder()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "encoder.pt"
            torch.save({"backbone.weight": torch.tensor(2.0)}, checkpoint)
            with patch(
                "worldmodels.vjepa.torch.hub.load",
                return_value=(encoder, nn.Linear(1, 1)),
            ):
                load_vjepa2_1_backbone(
                    "base",
                    checkpoint=checkpoint,
                    image_size=4,
                )
            self.assertEqual(encoder.weight.item(), 2.0)

    def test_latent_encoder_pools_official_patch_tokens(self) -> None:
        backbone = VJEPA2_1Backbone(TinyEncoder(), image_size=4)
        encoder = make_vjepa2_1_latent_encoder(
            backbone,
            latent_tokens=3,
            model_dim=8,
            pooler_heads=2,
            pooler_layers=1,
        )
        latents = encoder(torch.zeros(2, 3, 4, 4))
        self.assertEqual(latents.shape, (2, 3, 8))
        latents.square().mean().backward()
        self.assertIsNotNone(encoder.pooler.latent_queries.grad)
        self.assertIsNone(backbone.encoder.weight.grad)

    def test_loader_rejects_missing_checkpoint_before_hub_load(self) -> None:
        with patch("worldmodels.vjepa.torch.hub.load") as hub_load:
            with self.assertRaisesRegex(ValueError, "checkpoint is required"):
                load_vjepa2_1_backbone("base")
            hub_load.assert_not_called()

    def test_latent_encoder_loader_restores_pooler_weights(self) -> None:
        pooler = CrossAttentionPooler(
            latent_tokens=3,
            model_dim=8,
            heads=2,
            layers=1,
            input_dim=4,
        )
        with tempfile.TemporaryDirectory() as directory:
            pooler_checkpoint = Path(directory) / "pooler.pt"
            save_checkpoint(pooler_checkpoint, pooler)
            backbone = VJEPA2_1Backbone(TinyEncoder(), image_size=4)
            with patch(
                "worldmodels.vjepa.load_vjepa2_1_backbone",
                return_value=backbone,
            ):
                encoder = load_vjepa2_1_latent_encoder(
                    "base",
                    checkpoint=Path(directory) / "vjepa.pt",
                    pooler_checkpoint=pooler_checkpoint,
                    latent_tokens=3,
                    model_dim=8,
                    pooler_heads=2,
                    pooler_layers=1,
                    image_size=4,
                )
            self.assertTrue(
                torch.equal(encoder.pooler.latent_queries, pooler.latent_queries)
            )
            self.assertEqual(encoder(torch.zeros(1, 3, 4, 4)).shape, (1, 3, 8))

    def test_unknown_model_is_rejected_before_hub_load(self) -> None:
        with patch("worldmodels.vjepa.torch.hub.load") as hub_load:
            with self.assertRaisesRegex(ValueError, "unknown V-JEPA"):
                load_vjepa2_1_backbone("unknown")
            hub_load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

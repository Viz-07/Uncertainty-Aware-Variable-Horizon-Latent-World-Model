import unittest

import torch
from torch import nn

from worldmodels.encoder import CrossAttentionPooler, PatchLatentEncoder, encode_frames


class DummyBackbone(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.ones(1, 1, dim))

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        prefix = torch.zeros(
            patch_tokens.shape[0],
            1,
            patch_tokens.shape[-1],
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        return torch.cat((prefix, patch_tokens + self.offset), dim=1)


class PatchLatentEncoderTests(unittest.TestCase):
    def test_pooling_shape_and_frozen_backbone(self) -> None:
        backbone = DummyBackbone(dim=16)
        pooler = CrossAttentionPooler(
            latent_tokens=4,
            model_dim=16,
            heads=4,
            layers=1,
        )
        encoder = PatchLatentEncoder(backbone, pooler, prefix_tokens=1)
        encoder.train()
        self.assertFalse(backbone.training)
        self.assertFalse(backbone.offset.requires_grad)

        output = encoder(torch.randn(3, 25, 16))
        self.assertEqual(output.shape, (3, 4, 16))
        output.square().mean().backward()
        self.assertIsNone(backbone.offset.grad)
        self.assertIsNotNone(pooler.latent_queries.grad)

    def test_batched_frame_encoding_matches_full_encoding(self) -> None:
        backbone = DummyBackbone(dim=16)
        encoder = PatchLatentEncoder(
            backbone,
            CrossAttentionPooler(latent_tokens=4, model_dim=16, heads=4, layers=1),
            prefix_tokens=1,
        )
        frames = torch.randn(7, 25, 16)
        encoder.eval()
        expected = encoder(frames)
        encoder.train()
        actual = encode_frames(encoder, frames, batch_size=3)
        self.assertEqual(actual.shape, (7, 4, 16))
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertTrue(encoder.training)
        self.assertFalse(backbone.training)


if __name__ == "__main__":
    unittest.main()

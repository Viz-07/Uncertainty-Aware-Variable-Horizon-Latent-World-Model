import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from worldmodels.checkpoint import load_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_atomic_round_trip_with_optimizer(self) -> None:
        model = nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model(torch.ones(4, 3)).square().mean()
        loss.backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata={"step": 1})
            self.assertTrue(path.exists())
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

            restored_model = nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
            payload = load_checkpoint(
                path,
                restored_model,
                restored_optimizer,
            )
            self.assertEqual(payload["metadata"], {"step": 1})
            for expected, actual in zip(model.parameters(), restored_model.parameters()):
                self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(
                optimizer.state_dict()["param_groups"],
                restored_optimizer.state_dict()["param_groups"],
            )


if __name__ == "__main__":
    unittest.main()

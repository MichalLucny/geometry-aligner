"""Load the upstream GeDi descriptor model and run inference on CUDA."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from torch import nn


def canonicalize_patches(
    neighborhoods: NDArray[np.float32], sample_indices: NDArray[np.int64]
) -> NDArray[np.float32]:
    """Apply the upstream frame to centered, radius-normalized B×3×N neighborhoods."""
    import torch

    import pointnet2_ops._ext
    from _geometry_aligner_gedi import LRF

    with torch.inference_mode():
        points = torch.from_numpy(neighborhoods)
        # Upstream LRF squeezes the normal without preserving a singleton batch.
        frame_points = points.expand(2, -1, -1) if len(points) == 1 else points
        centers = frame_points.new_zeros((len(frame_points), 3))
        frames = LRF(r_lrf=1)._forward(centers, frame_points)[: len(points)]
        columns = torch.from_numpy(sample_indices).unsqueeze(1).expand(-1, 3, -1)
        sampled = points.gather(2, columns)
        return (frames.transpose(1, 2) @ sampled).numpy()


class GeDiModel:
    def __init__(self, network: nn.Module) -> None:
        self.network = network

    @classmethod
    def load(cls, checkpoint: Path) -> GeDiModel:
        """Load the original 3DMatch state dictionary into the native model."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GeDi requires a CUDA-enabled PyTorch installation and GPU")

        # Importing first makes a missing binary fail here, before upstream's JIT fallback.
        import pointnet2_ops._ext
        from _geometry_aligner_gedi import PointNet2Feature

        # The upstream checkpoint stores training options in an argparse Namespace.
        with torch.serialization.safe_globals([Namespace]):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network = PointNet2Feature(dim=32)
        network.load_state_dict(state["pnet_model_state_dict"])
        return cls(network.cuda().eval())

    def describe_patches(self, patches: NDArray[np.float32]) -> NDArray[np.float32]:
        """Describe canonicalized float32 patches in their original batch order."""
        import torch

        if patches.ndim != 3 or patches.shape[1:] != (3, 512):
            raise ValueError("GeDi patches must have shape (batch, 3, 512)")
        if patches.dtype != np.float32:
            raise ValueError("GeDi patches must have float32 dtype")
        if len(patches) == 0:
            return np.empty((0, 32), dtype=np.float32)

        with torch.inference_mode():
            inputs = torch.from_numpy(np.ascontiguousarray(patches)).to(device="cuda")
            return self.network(inputs).cpu().numpy()

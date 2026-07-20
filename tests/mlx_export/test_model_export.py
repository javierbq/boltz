import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from boltz_mlx_export.model_export import (
    export_state_dict,
    select_structure_state_dict,
)
from boltz_mlx_export.schema import ArtifactManifest


def test_structure_selection_excludes_non_structure_heads() -> None:
    """Confidence, affinity, and distogram weights do not reach iOS."""
    state = {
        "s_init.weight": torch.ones(4, 4),
        "structure_module.score_model.out.weight": torch.ones(4, 4),
        "confidence_module.head.weight": torch.ones(4, 4),
        "affinity_module.head.weight": torch.ones(4, 4),
        "distogram_module.to_distogram.weight": torch.ones(4, 4),
    }

    selected = select_structure_state_dict(state)

    assert set(selected) == {
        "s_init.weight",
        "structure_module.score_model.out.weight",
    }


def test_export_state_dict_writes_quantized_and_plain_tensors(tmp_path: Path) -> None:
    """A synthetic state produces a strict int8 model directory."""
    state = {
        "s_init.weight": torch.arange(128, dtype=torch.float32).reshape(2, 64),
        "s_norm.weight": torch.ones(2),
        "s_norm.bias": torch.zeros(2),
        "token_bonds.weight": torch.arange(2, dtype=torch.float32).reshape(2, 1),
        "confidence_module.head.weight": torch.ones(2, 64),
    }

    manifest = export_state_dict(
        state,
        output=tmp_path,
        eligible_matrix_names={"s_init.weight", "token_bonds.weight"},
        source_checkpoint_sha256="c" * 64,
    )

    arrays = load_file(tmp_path / "model.safetensors")
    assert set(arrays) == {
        "s_init.biases",
        "s_init.scales",
        "s_init.weight",
        "s_norm.bias",
        "s_norm.weight",
        "token_bonds.biases",
        "token_bonds.scales",
        "token_bonds.weight",
    }
    assert arrays["s_init.weight"].dtype == np.uint32
    assert arrays["token_bonds.weight"].shape == (2, 16)
    assert arrays["s_norm.weight"].dtype == np.float16
    assert not any(name.startswith("confidence_module") for name in arrays)
    assert ArtifactManifest.read(tmp_path / "manifest.json") == manifest

    tensor_specs = {tensor.name: tensor for tensor in manifest.tensors}
    assert tensor_specs["token_bonds.weight"].logical_shape == (2, 1)
    assert tensor_specs["token_bonds.weight"].physical_shape == (2, 64)
    assert json.loads((tmp_path / "manifest.json").read_text())["quantization"] == {
        "bits": 8,
        "group_size": 64,
        "mode": "affine",
    }

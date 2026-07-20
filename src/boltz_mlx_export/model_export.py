"""Convert pinned Boltz-2 structure weights into MLX Swift artifacts."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors.numpy import save_file

from boltz_mlx_export.names import select_structure_values, swift_tensor_name
from boltz_mlx_export.quantization import (
    INT8_BITS,
    INT8_GROUP_SIZE,
    quantize_affine_int8,
)
from boltz_mlx_export.schema import ArtifactManifest, TensorSpec

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet
    from pathlib import Path

    from torch import Tensor


def select_structure_state_dict(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Select only state required by the Boltz-2 structure path."""
    return select_structure_values(state)


def _numpy_parameter(tensor: Tensor) -> np.ndarray:
    value = tensor.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        value = value.to(torch.float16)
    array = value.numpy()
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float16, copy=False)
    return array


def export_state_dict(
    state: Mapping[str, Tensor],
    *,
    output: Path,
    eligible_matrix_names: AbstractSet[str],
    source_checkpoint_sha256: str,
) -> ArtifactManifest:
    """Write a deterministic, structure-only affine-int8 artifact directory."""
    selected = select_structure_state_dict(state)
    missing = set(eligible_matrix_names).difference(selected)
    if missing:
        message = (
            f"eligible matrix names are absent from structure state: {sorted(missing)}"
        )
        raise ValueError(message)

    arrays: dict[str, np.ndarray] = {}
    specs: list[TensorSpec] = []
    for torch_name, tensor in selected.items():
        name = swift_tensor_name(torch_name)
        if torch_name in eligible_matrix_names:
            quantized = quantize_affine_int8(_numpy_parameter(tensor))
            module_name = name.removesuffix(".weight")
            quantized_arrays = {
                f"{module_name}.weight": quantized.weight,
                f"{module_name}.scales": quantized.scales,
                f"{module_name}.biases": quantized.biases,
            }
            for quantized_name, array in quantized_arrays.items():
                arrays[quantized_name] = array
                is_weight = quantized_name.endswith(".weight")
                specs.append(
                    TensorSpec(
                        name=quantized_name,
                        shape=tuple(int(value) for value in array.shape),
                        dtype=str(array.dtype),
                        logical_shape=quantized.logical_shape if is_weight else None,
                        physical_shape=quantized.physical_shape if is_weight else None,
                    ),
                )
        else:
            array = _numpy_parameter(tensor)
            arrays[name] = array
            specs.append(
                TensorSpec(
                    name=name,
                    shape=tuple(int(value) for value in array.shape),
                    dtype=str(array.dtype),
                ),
            )

    output.mkdir(parents=True, exist_ok=True)
    save_file(dict(sorted(arrays.items())), output / "model.safetensors")
    manifest = ArtifactManifest.model_v1(
        source_checkpoint_sha256=source_checkpoint_sha256,
        tensors=tuple(sorted(specs, key=lambda spec: spec.name)),
        quantization={
            "bits": INT8_BITS,
            "group_size": INT8_GROUP_SIZE,
            "mode": "affine",
        },
    )
    manifest.write(output / "manifest.json")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_boltz2(checkpoint: Path) -> torch.nn.Module:
    from boltz.main import (  # noqa: PLC0415
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )
    from boltz.model.models.boltz2 import Boltz2  # noqa: PLC0415

    return Boltz2.load_from_checkpoint(
        checkpoint,
        strict=True,
        predict_args={
            "recycling_steps": 0,
            "sampling_steps": 20,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
        },
        map_location="cpu",
        diffusion_process_args=asdict(Boltz2DiffusionParams()),
        ema=False,
        use_kernels=False,
        pairformer_args=asdict(PairformerArgsV2()),
        msa_args=asdict(MSAModuleArgs(use_paired_feature=True)),
        steering_args=asdict(BoltzSteeringParams()),
    ).eval()


def _eligible_matrix_names(model: torch.nn.Module) -> set[str]:
    eligible: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            eligible.add(f"{module_name}.weight")
    return set(select_structure_values(dict.fromkeys(eligible)))


def export_checkpoint(*, checkpoint: Path, output: Path) -> ArtifactManifest:
    """Load and export the pinned production Boltz-2 checkpoint."""
    if not checkpoint.is_file():
        message = f"checkpoint does not exist: {checkpoint}"
        raise FileNotFoundError(message)
    model = _load_boltz2(checkpoint)
    return export_state_dict(
        model.state_dict(),
        output=output,
        eligible_matrix_names=_eligible_matrix_names(model),
        source_checkpoint_sha256=_sha256(checkpoint),
    )

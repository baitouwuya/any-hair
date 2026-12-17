"""Export AnyHairFlowNet to standard ONNX opset 17/18."""

from __future__ import annotations

import argparse
import hashlib
import io
import tempfile
from pathlib import Path

import torch
from torch import nn

from .cleanroom import (atomic_write, dataset_provenance, require_checkpoint_provenance, safe_path,
                        verify_cleanroom_dataset, write_model_provenance)
from .model import AnyHairFlowNet
from .paths import PATHS


def _model_from_checkpoint(checkpoint: str | Path) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return _load_model(ckpt)


def _load_model(ckpt: dict) -> tuple[nn.Module, dict]:
    config = dict(ckpt.get("model_config", {}))
    if not config:
        config = {"geom_dim": 13, "edge_dim": 3, "width": 160, "num_blocks": 6, "heads": 5}
    model = AnyHairFlowNet(**config)
    model.load_state_dict(ckpt.get("model", ckpt))
    return model, config


def export(
    model: nn.Module | None = None,
    checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    n_points: int = 8192,
    n_edges: int = 24576,
    geom_dim: int = 13,
    edge_dim: int = 3,
    opset: int = 18,
    cleanroom_ledger: str | Path | None = None,
    cleanroom_data: str | Path | None = None,
) -> Path:
    if opset not in (17, 18):
        raise ValueError("Only ONNX opset 17 and 18 are supported")
    if cleanroom_ledger is not None:
        if checkpoint is None or model is not None:
            raise PermissionError("Clean-room export needs an audited checkpoint, not an in-memory model")
        ledger = safe_path(cleanroom_ledger)
        rows = verify_cleanroom_dataset(cleanroom_data or ledger.parent, ledger)
        proof = dataset_provenance({row["file"]: row for row in rows.values()})
        payload = safe_path(checkpoint).read_bytes()
        ckpt = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        split = require_checkpoint_provenance(ckpt, proof)
        model, _ = _load_model(ckpt)
        output = safe_path(output or PATHS.cleanroom_onnx / f"anyhair-flow-opset{opset}.onnx")
        names = (output.name, "MODEL_PROVENANCE.json", "THIRD_PARTY_LICENSES.md")
        if output.suffix.lower() != ".onnx" or any((output.parent / n).exists() for n in names):
            raise PermissionError("Use a new .onnx filename in a directory without existing provenance files")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            staged = Path(work) / output.name
            buffer = io.BytesIO()
            _write_onnx(model, buffer, n_points, n_edges, geom_dim, edge_dim, opset)
            serialized = buffer.getvalue()
            atomic_write(staged, serialized)
            write_model_provenance(staged, hashlib.sha256(payload).hexdigest(), proof, split,
                                   model_sha256=hashlib.sha256(serialized).hexdigest())
            # Publish the release marker last.
            for name in (names[0], names[2], names[1]):
                (staged.parent / name).replace(output.parent / name)
        return output
    if model is None and checkpoint is not None:
        model, config = _model_from_checkpoint(checkpoint)
        geom_dim, edge_dim = int(config["geom_dim"]), int(config["edge_dim"])
    elif model is None:
        model = AnyHairFlowNet(geom_dim=geom_dim, edge_dim=edge_dim)
    else:
        config = getattr(model, "config", {})
        geom_dim = int(config.get("geom_dim", geom_dim))
        edge_dim = int(config.get("edge_dim", edge_dim))
    output = Path(output or PATHS.onnx / f"anyhair-flow-opset{opset}.onnx")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_onnx(model, output, n_points, n_edges, geom_dim, edge_dim, opset)
    return output


def _write_onnx(model, output, n_points, n_edges, geom_dim, edge_dim, opset):
    config = getattr(model, "config", {})
    geom_dim, edge_dim = int(config.get("geom_dim", geom_dim)), int(config.get("edge_dim", edge_dim))
    model.eval()
    device = next(model.parameters()).device
    example = (
        torch.randn(1, n_points, 3, device=device),
        torch.randn(1, n_points, 3, device=device),
        torch.randn(1, n_points, geom_dim, device=device),
        torch.randint(0, n_points, (1, n_edges, 2), dtype=torch.long, device=device),
        torch.randn(1, n_edges, edge_dim, device=device),
        torch.ones(1, n_points, device=device),
        torch.ones(1, n_edges, device=device),
    )
    torch.onnx.export(
        model,
        example,
        output,
        opset_version=opset,
        input_names=["pos", "normal", "geom_feats", "edge_index", "edge_geom", "point_mask", "edge_mask"],
        output_names=["flow", "confidence", "cut_logits"],
        dynamic_axes={
            "pos": {0: "batch"},
            "normal": {0: "batch"},
            "geom_feats": {0: "batch"},
            "edge_index": {0: "batch"},
            "edge_geom": {0: "batch"},
            "point_mask": {0: "batch"},
            "edge_mask": {0: "batch"},
            "flow": {0: "batch"},
            "confidence": {0: "batch"},
            "cut_logits": {0: "batch"},
        },
        do_constant_folding=True,
        external_data=False,
        dynamo=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--cleanroom-ledger", nargs="?", const=PATHS.cleanroom_ledger, type=Path)
    ap.add_argument("--cleanroom-data", type=Path, help="Dataset directory if different from ledger parent")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--n-points", type=int, default=8192)
    ap.add_argument("--n-edges", type=int, default=24576)
    ap.add_argument("--opset", type=int, choices=(17, 18), default=18)
    args = ap.parse_args()
    print(export(checkpoint=args.checkpoint, output=args.output, n_points=args.n_points, n_edges=args.n_edges, opset=args.opset,
                 cleanroom_ledger=args.cleanroom_ledger, cleanroom_data=args.cleanroom_data))


if __name__ == "__main__":
    main()

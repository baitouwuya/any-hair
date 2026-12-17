"""Export AnyHair-CardLock as the six-output opset-18 ONNX contract."""
from __future__ import annotations

import argparse
import hashlib
import io
import tempfile
from pathlib import Path

import torch

from .cleanroom import (atomic_write, dataset_provenance, require_checkpoint_provenance,
                        verify_cleanroom_dataset, write_model_provenance)
from .model_cardlock import AnyHairCardLockNet


INPUTS = ["pos", "normal", "geom_feats", "edge_index", "edge_geom", "point_mask", "edge_mask"]
OUTPUTS = ["flow", "confidence", "cut_logits", "lock_seam_logits", "card_uv", "lock_role_logits"]


def _model_from_checkpoint(path: Path) -> tuple[AnyHairCardLockNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True); config = dict(ckpt.get("model_config", {})); config.pop("task", None); config.pop("role_classes", None)
    model = AnyHairCardLockNet(**{k: config[k] for k in ("geom_dim", "edge_dim", "width", "num_blocks", "heads") if k in config})
    model.load_state_dict(ckpt.get("model", ckpt.get("state_dict", ckpt)), strict=True); model.eval(); return model, ckpt


def _write(model, output, n_points, n_edges, opset=18):
    config = model.config; model.eval(); example = (torch.randn(1, n_points, 3), torch.randn(1, n_points, 3), torch.randn(1, n_points, config["geom_dim"]), torch.randint(0, n_points, (1, n_edges, 2)), torch.randn(1, n_edges, config["edge_dim"]), torch.ones(1, n_points), torch.ones(1, n_edges))
    torch.onnx.export(model, example, output, opset_version=opset, input_names=INPUTS, output_names=OUTPUTS,
                      dynamic_axes={name: {0: "batch"} for name in INPUTS + OUTPUTS}, do_constant_folding=True,
                      external_data=False, dynamo=False)


def export(checkpoint: Path, output: Path, n_points=8192, n_edges=24576, cleanroom_ledger: Path | None = None, cleanroom_data: Path | None = None) -> Path:
    model, ckpt = _model_from_checkpoint(checkpoint)
    proof = None; split = None
    if cleanroom_ledger:
        if cleanroom_data is None: cleanroom_data = cleanroom_ledger.parent
        cleanroom_data = Path(cleanroom_data).expanduser().absolute().resolve()
        records = verify_cleanroom_dataset(cleanroom_data, cleanroom_ledger)
        proof = dataset_provenance({p.relative_to(cleanroom_data).as_posix(): row for p, row in records.items()})
        split = require_checkpoint_provenance(ckpt, proof)
    output = output.expanduser().absolute().resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.casefold() != ".onnx": raise ValueError("--output must be an .onnx path")
    if cleanroom_ledger and any((output.parent / n).exists() for n in ("MODEL_PROVENANCE.json", "THIRD_PARTY_LICENSES.md", output.name)):
        raise PermissionError("refusing to overwrite a published clean-room model directory")
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        staged = Path(td) / output.name; _write(model, staged, n_points, n_edges, 18)
        blob = staged.read_bytes(); atomic_write(output, blob)
        if proof is not None: write_model_provenance(output, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), proof, split, model_sha256=hashlib.sha256(blob).hexdigest())
    return output


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--n-points", type=int, default=8192); ap.add_argument("--n-edges", type=int, default=24576); ap.add_argument("--cleanroom-ledger", type=Path); ap.add_argument("--cleanroom-data", type=Path)
    args = ap.parse_args(); print(export(args.checkpoint, args.output, args.n_points, args.n_edges, args.cleanroom_ledger, args.cleanroom_data))


if __name__ == "__main__": main()

"""Small production-contract smoke test: loss drop, symmetry, and ONNX parity."""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .export_onnx import export
from .model import AnyHairFlowNet, flow_loss


def run(steps: int = 5, n_points: int = 128, n_edges: int = 384) -> dict[str, float | bool | int]:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    valid_points = max(8, n_points - 16)
    valid_edges = max(16, n_edges - 32)
    pos = torch.randn(1, n_points, 3)
    normal = F.normalize(torch.randn_like(pos), dim=-1)
    geom = torch.randn(1, n_points, 13)
    edge_index = torch.randint(0, valid_points, (1, n_edges, 2))
    edge_geom = torch.randn(1, n_edges, 3)
    gt_flow = F.normalize(torch.randn_like(pos), dim=-1)
    gt_cut = torch.randint(0, 2, (1, n_edges, 1)).float()
    convex = torch.zeros_like(gt_cut)
    point_mask = torch.zeros(1, n_points)
    point_mask[:, :valid_points] = 1.0
    edge_mask = torch.zeros(1, n_edges)
    edge_mask[:, :valid_edges] = 1.0
    model = AnyHairFlowNet(width=80, num_blocks=4, heads=5)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    first = last = 0.0
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        pf, pc, pe = model(pos, normal, geom, edge_index, edge_geom, point_mask, edge_mask)
        loss = flow_loss(pf, gt_flow, pc, pe, gt_cut, convex, point_mask, edge_mask)
        loss.backward()
        opt.step()
        first = loss.item() if i == 0 else first
        last = loss.item()

    model.eval()
    with torch.no_grad():
        reference = model(pos, normal, geom, edge_index, edge_geom, point_mask, edge_mask)
        swapped = model(pos, normal, geom, edge_index.flip(-1), edge_geom, point_mask, edge_mask)
    reciprocal_error = max(float((a - b).abs().max()) for a, b in zip(reference, swapped))
    reciprocal_invariant = reciprocal_error < 2e-5

    parity = False
    tracer_warnings = 0
    onnx_error = float("inf")
    try:
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as td:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                path = export(model=model, output=Path(td) / "smoke.onnx", n_points=n_points, n_edges=n_edges, opset=18)
            tracer_warnings = sum("TracerWarning" in str(item.message) for item in caught)
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            feeds = {
                "pos": pos.numpy(),
                "normal": normal.numpy(),
                "geom_feats": geom.numpy(),
                "edge_index": edge_index.numpy(),
                "edge_geom": edge_geom.numpy(),
                "point_mask": point_mask.numpy(),
                "edge_mask": edge_mask.numpy(),
            }
            got = sess.run(None, feeds)
            ref = [item.detach().numpy() for item in reference]
            onnx_error = max(float(np.max(np.abs(a - b))) for a, b in zip(got, ref))
            parity = onnx_error < 2e-3
    except (ImportError, RuntimeError, TypeError, ValueError):
        parity = False

    return {
        "first_loss": first,
        "last_loss": last,
        "loss_decreased": last < first,
        "reciprocal_error": reciprocal_error,
        "reciprocal_invariant": reciprocal_invariant,
        "tracer_warnings": tracer_warnings,
        "onnx_max_abs_error": onnx_error,
        "onnx_parity": parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    result = run(args.steps)
    print(result)
    required = result["loss_decreased"] and result["reciprocal_invariant"] and result["tracer_warnings"] == 0 and result["onnx_parity"]
    raise SystemExit(0 if required else 1)


if __name__ == "__main__":
    main()

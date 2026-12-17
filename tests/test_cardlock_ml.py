"""Fast CardLock contract tests; no Blender, dataset batch, or GPU training."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ml.cleanroom import verify_cleanroom_dataset
from ml.data_cardlock_cc0 import generate
from ml.data_cardlock_common import card_specs, finalize_source, fuse_variants, make_card_mesh
from ml.data_cardlock_vrm import _research_output
from ml.export_cardlock_onnx import export
from ml.model_cardlock import AnyHairCardLockNet, _augment_cardlock_packed, cardlock_loss, prepare_cardlock_sample


class CardLockMLTests(unittest.TestCase):
    def _packed(self):
        specs = card_specs("side-swept-bangs", 3, 8)
        source = finalize_source(make_card_mesh(specs), specs)
        return prepare_cardlock_sample(dict(next(iter(fuse_variants(source, 3)))[1]), 32, 64)

    def test_cc0_variants_ledger_and_roles(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); paths = generate(5, ["side-swept-bangs"], root, locks=8)
            self.assertEqual(len(paths), 3)
            self.assertEqual(len(verify_cleanroom_dataset(root, root / "LICENSE_LEDGER.jsonl")), 3)
            for path in paths:
                with np.load(path) as z: self.assertEqual(set(np.unique(z["gt_lock_role"]).tolist()), set(range(5)))

    def test_model_symmetry_loss_and_mirror_invariance(self):
        packed = self._packed(); model = AnyHairCardLockNet(); x = {k: torch.from_numpy(packed[k])[None] for k in ("pos", "normal", "geom", "edge_index", "edge_geom", "point_mask", "edge_mask")}
        out = model(x["pos"], x["normal"], x["geom"], x["edge_index"], x["edge_geom"], x["point_mask"], x["edge_mask"])
        reversed_edges = x["edge_index"].flip(-1); rev = model(x["pos"], x["normal"], x["geom"], reversed_edges, x["edge_geom"], x["point_mask"], x["edge_mask"])
        self.assertTrue(torch.allclose(out[3], rev[3], atol=1e-6))
        gt_uv = torch.from_numpy(np.concatenate((packed["gt_abs_u"], packed["gt_v_progress"]), -1))[None]
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = cardlock_loss(out[0], torch.from_numpy(packed["flow"])[None], out[1], out[2], torch.from_numpy(packed["cut"])[None], out[3], torch.from_numpy(packed["gt_lock_seam"])[None], out[4], gt_uv, out[5], torch.from_numpy(packed["gt_lock_role"])[None], convex_ridge=torch.from_numpy(packed["convex"])[None], point_mask=x["point_mask"], edge_mask=x["edge_mask"], edge_azimuth=torch.from_numpy(packed["edge_azimuth"])[None])
        loss.backward(); self.assertTrue(torch.isfinite(loss).item())
        mirrored = _augment_cardlock_packed(packed, np.random.default_rng(1)); self.assertTrue(np.array_equal(mirrored["gt_lock_role"], packed["gt_lock_role"]))

    def test_frontal_seam_weighting_and_research_gate(self):
        p = self._packed(); b, e = 1, len(p["edge_mask"]); zeros = torch.zeros((b, e, 1)); one = torch.ones((b, e, 1)); flow = torch.from_numpy(p["flow"])[None]; uv = torch.from_numpy(np.concatenate((p["gt_abs_u"], p["gt_v_progress"]), -1))[None]; roles = torch.from_numpy(p["gt_lock_role"])[None]
        common = dict(pred_flow=flow, gt_flow=flow, pred_confidence=torch.ones((1, len(p["point_mask"]), 1)), pred_cut=zeros, gt_cut=one, lock_seam_logits=zeros, gt_lock_seam=one, card_uv=uv, gt_card_uv=uv, lock_role_logits=torch.zeros((1, len(p["point_mask"]), 5)), gt_lock_role=roles, point_mask=torch.from_numpy(p["point_mask"])[None], edge_mask=torch.from_numpy(p["edge_mask"])[None])
        frontal = cardlock_loss(**common, edge_azimuth=torch.zeros((1, e, 1))); rear = cardlock_loss(**common, edge_azimuth=torch.full((1, e, 1), 1.5)); self.assertGreater(float(frontal), float(rear))
        with self.assertRaises(PermissionError): _research_output(Path(tempfile.gettempdir()) / "ordinary-output")

    def test_opset18_onnx_contract_and_parity(self):
        try:
            import onnxruntime as ort
        except ImportError: self.skipTest("onnxruntime unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); model = AnyHairCardLockNet(); ckpt = root / "model.pt"; torch.save({"model": model.state_dict(), "model_config": model.config}, ckpt); out = export(ckpt, root / "anyhair-cardlock-opset18.onnx", 32, 64)
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]); self.assertEqual([x.name for x in sess.get_outputs()], ["flow", "confidence", "cut_logits", "lock_seam_logits", "card_uv", "lock_role_logits"])
            p = self._packed(); feeds = {"pos": p["pos"][None], "normal": p["normal"][None], "geom_feats": p["geom"][None], "edge_index": p["edge_index"][None], "edge_geom": p["edge_geom"][None], "point_mask": p["point_mask"][None], "edge_mask": p["edge_mask"][None]}; expected = [v.detach().numpy() for v in model(*[torch.from_numpy(feeds[n]) for n in ("pos", "normal", "geom_feats", "edge_index", "edge_geom", "point_mask", "edge_mask")])]; actual = sess.run(None, feeds)
            for a, b in zip(expected, actual): np.testing.assert_allclose(a, b, atol=1e-3, rtol=1e-3)


if __name__ == "__main__": unittest.main()

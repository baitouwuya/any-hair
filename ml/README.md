# AnyHair Flow ML

This directory contains the production UV-free directed-hair-flow and edge-cut
model for the USC-HairSalon + VRoid sample set. The implementation is pure
PyTorch and exports an ONNX Runtime opset 17/18 graph.

## Data contract

Each processed `.npz` contains face samples:

- `pos`, `normal`, `flow`: `(F, 3)` float32 arrays;
- `geom_feats`: `(F, 13)` float32 UV-free geometry features;
- `edge_index`: `(E, 2)` face IDs for welded mesh edges;
- `edge_geom`: `(E, 3)` signed dihedral angle, normal-facing cosine, convex flag;
- `cut_edge`, `is_convex_ridge`: `(E, 1)` labels.

`model.py` owns the shared deterministic packer used by training and inference.
It voxel-downsamples faces when needed, preserves the exact face-to-node inverse
map, serializes nodes by 3-D Morton order, remaps and deduplicates undirected
edges, then emits `point_mask` and `edge_mask` for zero-padding-safe losses and
metrics.

## Training

The trainer groups style variants by base hairstyle ID before splitting, so
`foo-volumetric` and `foo-ridge` cannot land in different splits. USC and VRoid
groups are stratified independently with a deterministic seed.

```bash
/home/baitouwuya/venvs/anyhair-flow/bin/python -m ml.train \
  --data /mnt/d/Library/3D-Assets/Hair-Datasets/processed-flow-v1 \
  --workers 4 --cache-ram --batch 1 --amp bf16 \
  --checkpoint /mnt/d/Output/AI/AnyHair-Flow/last.pt
```

The run writes `last.pt`, `best.pt`, TensorBoard scalars, and a JSON epoch
history under `D:\Output\AI\AnyHair-Flow` by default. Checkpoint metadata stores
`geom_dim`, `edge_dim`, `width`, `num_blocks`, and `heads`, so export does not
need duplicated architecture flags.

## Export

```bash
/home/baitouwuya/venvs/anyhair-flow/bin/python -m ml.export_onnx \
  --checkpoint /mnt/d/Output/AI/AnyHair-Flow/best.pt \
  --output /mnt/d/Library/AI-Models/AnyHair-Flow/anyhair-flow.onnx \
  --opset 18
```

ONNX inputs are `pos`, `normal`, `geom_feats`, `edge_index`, `edge_geom`,
`point_mask`, and `edge_mask`; only batch is dynamic. The default production
configuration is width 160 with six alternating 32/64/128 serialized windows,
two symmetric edge-aggregation stages, tangent-plane flow, confidence, and
edge-cut heads.

## Real-mesh inference

```bash
/home/baitouwuya/venvs/anyhair-flow/bin/python -m ml.infer \
  path/to/hair.glb path/to/anyhair-flow.onnx \
  --provider auto \
  --output hair.diagnostics.json \
  --scatter-output hair.predictions.npz
```

`infer.py` accepts `.glb`, `.obj`, and `.vrm` through `trimesh`, applies the
same canonical coordinate conversion and packer, and scatters flow to every
original triangle and cut probabilities to every original welded edge. The JSON
diagnostics include latency, face/edge counts, mean confidence, convex-ridge
protection, predicted cut ratio, and comparison against the native
`facing < 0.40` heuristic.

## Verification

```bash
wsl -d Ubuntu-24.04 --exec /home/baitouwuya/venvs/anyhair-flow/bin/python \
  -m ml.smoke_test
```

The smoke test requires a decreasing masked loss, reciprocal endpoint-order
invariance, zero `TracerWarning`s, and ONNX parity. It is intentionally small
and does not start full dataset training.

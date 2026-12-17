# AnyHair Hair-Card Geometric Prior Contract (`CardLock-WLR v2`) — Handoff for Conversation `9b4fc559`

> **URGENT UPDATE (2026-12-12, Audited by `gpt-6.3-astra`)**:
> This document **supersedes** the previous `LockIR v1` draft (`abs_u = |2*U - 1|` + `lock_seam_prob` hard-cut design).
> Forensic code & real-VRM geometry auditing uncovered **3 structural defects** in the v1 `ml/data_cardlock_vrm.py` / `ml/infer_cardlock.py` contract that MUST be fixed before scaling `AnyHair-CardLock` training in conversation `9b4fc559-819c-4f2a-862e-1220b6db126a`.

---

## 1. Proven Defects in the Old v1 CardLock Contract (DO NOT TRAIN ON v1 LABELS!)

1. **Structural VRM `UV-U` Label Corruption (`ml/data_cardlock_vrm.py:59`)**:
   - Old code computed `abs_u = |2 * U_norm - 1|` assuming `U = 0.5` is the front crest spine.
   - On a 4-sided VRoid diamond tube unwrapped around its perimeter `L, F, R, D, L` at `U = 0, 0.25, 0.5, 0.75, 1.0`, `|2*U - 1|` evaluates to `1.0, 0.5, 0.0, 0.5, 1.0` — **putting `0.0` (the supposed "spine") directly on the RIGHT SIDE EDGE `R`, NOT the front crest `F`!** Rotating a texture seam flips the supervision target without changing a single 3D vertex.
2. **Radial-Distance Flow-Flip Defect (`ml/data_cardlock_vrm.py:63`)**:
   - Flipping an already-oriented flow vector by radial distance correlation breaks on inward C-curls, cheek-hugging side locks, and side-part sweeps where distance from head center decreases toward the tip.
3. **Inference Key Mismatch & Silent Zero-Evidence Pollution (`ml/infer_cardlock.py:45–56`)**:
   - `ml/infer_cardlock.py:56` exports **face pairs**, whereas native C++ (`native/src/card_ribbon_locks.hpp:39,45`) expects **welded vertex keys**!
   - Collapsed or unmapped edges are silently filled with `0.0` (`infer_cardlock.py:45–54`), which downstream solvers falsely treat as high-confidence negative ("not a boundary") evidence instead of `mask = 0` missing evidence.
   - Centroid-only nearest-16 transfer (`ml/data_cardlock_common.py:309–349`) can fall back to normal-incompatible faces instead of masking ambiguous/occluded transfer zones.

---

## 2. Core Architectural Alignment: Whole-Lock Ribbon Reconstruction (WLR)

AnyHair's Hair-Card solver is migrating to **Whole-Lock Ribbon Reconstruction (WLR)** (`wlr_hair_cards_redesign.md`).
- An observed hair mesh surface is $S \approx \mathrm{VisibleEnvelope}(B \cup R_1 \cup \dots \cup R_n)$, **NOT** a disjoint partition $S = \bigsqcup_i P_i$.
- A hard face-seam classifier cannot distinguish whether a disappeared ridge **terminates**, **passes underneath another lock**, or **continues across a smooth fused bridge**.
- Therefore, the ML model's job in WLR is **predicting UV-free observable 3D lock geometry, continuation across occlusions, and calibrated uncertainty masks** (consumed as optional inverse-variance weighted priors in WLR Stages B & C).

---

## 3. UV-Free Geometric Ground-Truth Extraction (`CardLock-WLR` Dataset Recipe)

Reuse clean-room GLB decoding, world-space skinning, head estimation, and strict dual-track isolation (`cleanroom-commercial` vs `_quarantine_nc`) from `ml/data_cleanroom_vrm.py:299,328,395`, **removing all UV dependencies from ground-truth label extraction**:

1. **Pure 3D Strip-Ring Extraction (Zero UV Dependency)**:
   - Weld coincident vertices **only** when adjacency, normals, and manifold continuation agree (never fuse merely touching cards).
   - Recover longitudinal ring sequences directly from quad/strip topology, paired side rails, cross-sectional 4-cycles/3-chains, and root/tip cap structure; reject ambiguous branched components.
2. **Intrinsic Root→Tip Orientation**:
   - Orient each ring chain using scalp attachment, skull proximity, and VRM spring-chain root hierarchy (where present) + terminal taper/cap evidence.
   - Compute ring centers $c_j$, physical arc $s_j = \sum_{k<j}\|c_{k+1}-c_k\|$, normalized physical progress $u_j = s_j / s_m \in [0, 1]$, and unit tangent $T_j = \mathrm{unit}(c_{j+1} - c_{j-1})$. If polarity is genuinely ambiguous, supervise **unsigned** tangent only (`polarity_valid = 0`).
3. **Pure 3D Cross-Section Measurement**:
   - Project ring vertices onto the perpendicular plane $P_j = I - T_j T_j^\top$.
   - Recover major lateral axis $B_j$ by robust projected PCA or opposing side rails (transported smoothly along the strip), and outward normal $N_j = B_j \times T_j$ by exterior visibility.
   - Express each ring point in local section coordinates $x = (p - c_j) \cdot B_j$, $y = (p - c_j) \cdot N_j$:
     - Recover lateral extrema $L$ ($x_L$), $R$ ($x_R$), and outward crest $F$ ($x_F, y_F$) purely from 3D geometry (never texture UV!).
     - Measure physical width $W = x_R - x_L$ (split into $w_L = x_F - x_L$, $w_R = x_R - x_F$), crest asymmetry $\xi \in (-1, 1)$, outer arch $a = y_F - y_{\mathrm{chord}}(x_F)$, and backing depth $b = y_{\mathrm{chord}}(x_D) - y_D$. Mask near-circular or flat-crest rings where axis/crest is ambiguous.
4. **Geometric Transverse Coordinate $d_\perp$ (Replaces Broken `abs_u`)**:
   - Define signed geometric transverse coordinate:
     - Left of crest ($x \le x_F$): $d_\perp = (x - x_F) / \max(x_F - x_L, \epsilon) \in [-1, 0]$
     - Right of crest ($x > x_F$): $d_\perp = (x - x_F) / \max(x_R - x_F, \epsilon) \in (0, 1]$
   - Result: **`d_perp == 0` is GUARANTEED to lie on the true 3D exterior crest `F`**, and `d_perp == ±1` lies on the true left/right edges! Backing faces receive a distinct surface-side flag, never a false exterior crest label.
5. **Degradation & Closest-Point Surface Transfer**:
   - Generate diverse multi-resolution fused variants (voxel remesh, local bridges, Laplacian/Taubin smoothing, decimation, missing spans, controlled occlusions) while retaining untouched original cards as teacher geometry.
   - Transfer labels via **true closest triangle point** (not face centroids!) with sheet, normal, and visibility compatibility weights $p_j \propto \exp(-d_j^2/(2\sigma_d^2) - \lambda_n(1 - n_j\cdot n))$.
   - **Mask** (`valid = 0`) high-entropy ambiguous assignments, missing witnesses, and degenerate tangent projections rather than forcing an arbitrary winner. Split train/val strictly by source avatar/style family **before** generating degraded variants.

---

## 4. Exact Replacement Tensor Contract (`CardLock-WLR v2`)

All per-face/per-edge/per-pair tensors MUST include explicit **validity masks** and **mesh alignment metadata** (mesh fingerprint, canonical frame, skull radius `R`, face ordering, explicit **welded vertex endpoint keys** for every edge, pair indices, and normalization metadata). Missing predictions MUST carry `mask = 0`, never `0.0` probability!

| Output Head | Shape | Geometric Supervision & WLR Consumer |
|---|---|---|
| `flow`, `polarity_conf` | `(F, 3)`, `(F, 1)` | Tangent-projected source $T$ + independent direction validity → WLR Stage B tracing |
| `crest_offset`, `crest_prob` | `(F, 3)`, `(F, 1)` | $(F(s) - p)/R$ + $\exp(-d_\perp^2/(2\sigma_c^2))$ on exterior faces → WLR Stage B ridge voting |
| `lateral`, `progress` | `(F, 1)`, `(F, 1)` | Signed geometric $d_\perp \in [-1,1]$ and physical arc $s/L \in [0,1]$ (**NEVER texture UV!**) → local consistency & endpoints |
| `section` | `(F, 5)` | Original ring $(w_L/R, w_R/R, a/R, b/R, \xi)$ with per-channel validity mask → Stage D width/arch priors |
| `events` | `(F, 6)` | Physical-distance Gaussian kernels $\exp(-g_e^2/(2\sigma_e^2))$ for 6 independent events: `root`, `terminal`, `blunt_rim`, `lateral_rim`, `gather_throat`, `occlusion_boundary` |
| `edge_evidence` | `(E, 3)` | `same_sheet_continuation`, `geometric_valley`, `physical_barrier` (owner-change kept ONLY as optional auxiliary loss, never a hard cut) |
| `continuation` *(Stage C pair head)* | `(P, 3)` | Candidate tracklet-pair logits: `same_lock_continuation`, `different_lock`, `unresolved` (trained from teacher IDs across deliberately occluded/removed spans + hard negatives from parallel locks & braid crossings) |
| `depth_order` *(Stage C pair head)* | `(P, 3)` | `front`, `behind`, `unknown` in a specific overlap interval from signed teacher-sheet separation |
| `confidence` | Per head/channel | Calibrated uncertainty $\sigma^2$ + validity mask; fused at runtime by inverse variance $q_{\mathrm{ML}} = m \cdot c / \max(\sigma^2, \epsilon)$, capped relative to reliable geometry |

### Loss & Training Notes
- Use **masked, face-area-balanced losses** $L_h = \sum m_h q_h A_f \ell_h / \sum m_h q_h A_f$: cosine / unsigned-cosine for `flow`, Huber for physical fields (`crest_offset`, `lateral`, `progress`, `section`), Focal/BCE for `events`, calibrated pairwise CE for `continuation` & `depth_order`.
- Preserve fine frontal bangs (`0.09R–0.18R`) via **scale-stratified sampling** rather than inflating hard-seam weights.
- Recompute mirrored lateral sign (`d_perp`, `xi`) and depth conventions cleanly under left-right augmentation.
- Retain `AnyHair-Flow` FlowNet checkpoints as optional backbone warm-start; **do NOT reuse old v1 CardLock UV head weights**.
- Strictly maintain **Track A (`cleanroom-commercial` ledger)** vs **Track B (`_quarantine_nc`)** physical isolation.

---

## 5. Ready-to-Paste Handoff Prompt for Conversation `9b4fc559-819c-4f2a-862e-1220b6db126a`

> 请读取已升级的契约文档 `d:\Projects\Blender\mesh-to-groom\docs\hair_card_lock_ir_contract.md`（`CardLock-WLR v2`）：
> 刚刚由 `gpt-6.3-astra` 审计源码发现了旧版 `ml/data_cardlock_vrm.py` 与 `ml/infer_cardlock.py` 的 **3 处结构性 Bug**（必须先修再训）：
> 1. `ml/data_cardlock_vrm.py:59` 的 `abs_u = |2*U_norm - 1|` 在四面菱形发片上会把 `0`（所谓中脊）标到**右侧边缘**而非正面脊顶，且 `:63` 径向距离翻向会在内扣卷/侧扫发上误翻；
> 2. `ml/infer_cardlock.py:56` 导出的是面片对，与 C++ 预期的焊接顶点键错位，且未映射边静默填 `0.0` 会污染负证据；
> 3. `ml/data_cardlock_common.py:309–349` 仅做 16 面心近似迁移，遇到模糊/遮挡区会强行回退到法向不兼容面。
>
> 请在严格保持 `cleanroom-commercial` 与 `_quarantine_nc` 双轨隔离的前提下，按文档第 3–4 节建立**纯三维无 UV 的 `CardLock-WLR v2` 数据合成与多头模型**（可继续热启动 `AnyHair-Flow` 骨干，但弃用旧 v1 UV 头），并在未见过的 6 个 Tripo 模型（`ex06/ex10/ex11/ex12/ex01/ex08`）上可视化验收 `crest_prob`、几何 `lateral d_perp`、物理 `progress` 与 6 类 `events`（特别核对 `ex10` 齐眉底沿 `blunt_rim` 与 `ex06/ex11` 脊峰清晰度）。

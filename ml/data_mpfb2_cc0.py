"""Convert reviewed MakeHuman/MPFB2 low-poly hair and catalog aligned P1 hats.

python -m ml.data_mpfb2_cc0 --base-obj PATH --base-sha256 REVIEWED_CC0_HASH
Use --asset-review PATH for a JSON map of root-relative OBJ paths to license_spdx,
sha256, (mhclo_sha256 for paired assets), title, creator and url. Otherwise explicit
license & author headers in .mhclo/.obj are required. Package names alone do not
establish a license. Inputs must be extracted; this converter does not fetch assets.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .cleanroom import (SOURCE_NAMES, atomic_write, credit, evidence, normalize_cc,
                        publish_sample, safe_path)
from .data_cleanroom_vrm import mesh_sample, uv_hair_labels
from .paths import PATHS

PACKS = "https://static.makehumancommunity.org/assets/assetpacks/"
HATS = re.compile(r"(?:^|/)hats[_ -]?(0[1-4])(?:[/_-]|$)", re.I)
HAIR_DIR = re.compile(r"(?:^|/)(?:hair|hair01[_-]cc0)(?:/|$)", re.I)
HEADER = re.compile(r"^#\s*(author|creator|license|license_spdx|license_url|source(?:_url)?|title)\s*[:=]\s*(.+)$", re.I)


def read_obj(path):
    """Keep UVs per face corner (seams and mirrored chart polarity are not welded)."""
    verts, uv, faces, tex = [], [], [], []

    def index(value, count):
        i = int(value)
        i = i-1 if i > 0 else count+i if i < 0 else -1
        if i < 0 or i >= count:
            raise ValueError("OBJ index outside its list")
        return i

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        key, args = parts[0], parts[1:]
        if key == "v":
            verts.append([float(v) for v in args[:3]])
        elif key == "vt":
            uv.append([float(v) for v in args[:2]])
        elif key == "f" and len(args) >= 3:
            p = [x.split("/") for x in args]
            f = [index(x[0], len(verts)) for x in p]
            t = [index(x[1], len(uv)) if len(x) > 1 and x[1] else -1 for x in p]
            for i in range(1, len(p)-1):
                faces.append([f[0], f[i], f[i+1]])
                tex.append([t[0], t[i], t[i+1]])
    v, f = np.asarray(verts, float), np.asarray(faces, np.int64).reshape(-1, 3)
    if not len(f) or v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Missing or non-finite OBJ geometry")
    t = np.asarray(tex, np.int64)
    corners = np.full((*t.shape, 2), np.nan)
    if np.any(t >= 0):
        corners[t >= 0] = np.asarray(uv, float)[t[t >= 0]]
    return v, f, corners


def read_binding(path):
    obj, name, table, scales = None, path.stem, [], {}
    in_verts = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        tokens = line.split("#", 1)[0].split()
        if not tokens:
            continue
        key, args = tokens[0], tokens[1:]
        if key == "obj_file":
            obj = " ".join(args)
        elif key == "name":
            name = " ".join(args)
        elif key in {"x_scale", "y_scale", "z_scale"}:
            a, b, denom = args
            scales[key[0]] = (int(a), int(b), float(denom))
        elif key == "verts" and args:
            in_verts = True
        elif key in {"material", "vertexboneweights"}:
            continue
        elif in_verts and key.isdigit():
            if not args:
                table.append(([int(key)]*3, [1., 0., 0.], [0., 0., 0.]))
            elif len(tokens) >= 9:
                table.append(([int(v) for v in tokens[:3]], [float(v) for v in tokens[3:6]],
                              [float(v) for v in tokens[6:9]]))
            else:
                raise ValueError("Invalid MHCLO binding row")
        elif in_verts:
            in_verts = False
    if not obj or not table:
        raise ValueError("MHCLO lacks obj_file or bindings")
    return obj, name, table, scales


def fit(vertices, rows, scales, base):
    if len(vertices) != len(rows):
        raise ValueError("OBJ and MHCLO vertex counts differ")
    ix, weight, offsets = map(np.asarray, zip(*rows))
    if (ix.min() < 0 or ix.max() >= len(base) or not np.isfinite(offsets).all()
            or not np.allclose(weight.sum(1), 1., atol=.015)):
        raise ValueError("MHCLO data does not fit the pinned base topology")
    size = np.ones(3)
    for axis, key in enumerate("xyz"):
        if key in scales:
            a, b, denom = scales[key]
            if not 0 <= a < len(base) or not 0 <= b < len(base) or not np.isfinite(denom) or denom <= 0.:
                raise ValueError("Invalid MHCLO axis scale")
            size[axis] = abs(base[a, axis]-base[b, axis])/denom
    fitted = (base[ix]*weight[..., None]).sum(1) + offsets*size
    return fitted, (base[ix]*weight[..., None]).sum(1)


def frame(p):
    # MakeHuman native assets: decimetres, Y-up (the front is +Z).
    return .1 * p[:, [2, 0, 1]]


def head_geometry(base):
    from scipy.spatial import cKDTree
    p = frame(base)
    top = np.quantile(p[:, 2], .999)
    skin = p[p[:, 2] >= top-.24]
    if len(skin) < 60 or not 1.0 < np.ptp(p[:, 2]) < 2.5:
        raise ValueError("Expected unscaled neutral full-body MakeHuman stock basemesh")
    cap = skin[skin[:, 2] >= top-.15]
    center = (np.quantile(cap, .03, axis=0) + np.quantile(cap, .97, axis=0))*.5
    center[2] = top-.095
    tree = cKDTree(skin-center)
    return center, tree


def declarations(paths):
    data = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                match = HEADER.match(line.strip())
                if match:
                    key, val = match.groups()
                    data.setdefault(key.casefold(), []).append(val.strip())
    return data


def checked_asset(root, obj, mhclo, review, pack):
    paths = [obj] + ([mhclo] if mhclo is not None else [])
    inputs = [evidence(p, root) for p in paths]
    fields = declarations(paths)
    entry = review.get(inputs[0]["path"])
    licenses = [normalize_cc(l) for k in ("license", "license_spdx", "license_url") for l in fields.get(k, [])]
    if entry is not None:
        if inputs[0]["sha256"] != entry["sha256"] or (mhclo is not None and inputs[1]["sha256"] != entry["mhclo_sha256"]):
            raise PermissionError("Asset does not match its reviewed SHA-256")
        spdx = normalize_cc(entry["license_spdx"])
        if any(l != spdx for l in licenses):
            raise PermissionError("Embedded license conflicts with reviewed license")
        author, title, url = entry["creator"], entry["title"], entry["url"]
    else:
        if not licenses or len(set(licenses)) != 1:
            raise PermissionError("Missing or conflicting asset-level license declaration")
        if mhclo is None and inputs[0]["path"].casefold().endswith("base.obj"):
            raise PermissionError("Base geometry is not a hair asset")
        spdx = licenses[0]
        authors = fields.get("author", []) + fields.get("creator", [])
        if len(set(authors)) != 1 or authors[0].casefold() in ("unknown", "none"):
            raise PermissionError("Missing or ambiguous asset author")
        author = authors[0]
        title = fields.get("title", [obj.stem])[0]
        authored_urls = fields.get("source_url", []) + fields.get("source", [])
        if spdx == "CC-BY-4.0" and not authored_urls:
            raise PermissionError("CC-BY requires an asset source URL or reviewed attribution")
        url = authored_urls[0] if authored_urls else PACKS + (pack + ".html" if pack else "")
    return inputs, spdx, credit(title, author, url, spdx, "Extracted rest mesh; canonicalized to the neutral head frame and added verified UV flow labels for hair.")


def discovered(root):
    paired = set()
    locations = []
    for p in sorted(root.rglob("*.mhclo")):
        rel = p.relative_to(root).as_posix()
        hat = HATS.search(rel)
        weak_hair = bool(HAIR_DIR.search(rel) or re.search(r"hair|bang|braid", p.stem, re.I))
        if not (hat or weak_hair):
            continue
        try:
            p = safe_path(p, within=root)
            obj_name, title, mapping, scales = read_binding(p)
            if Path(obj_name).name != obj_name or not obj_name.lower().endswith(".obj"):
                raise PermissionError("MHCLO must refer to a sibling OBJ")
            obj = safe_path(p.parent / obj_name, within=root)
            paired.add(obj)
            locations.append((obj, p, title, mapping, scales, "hats" + hat[1] if hat else None))
        except (OSError, PermissionError, ValueError) as exc:
            print(f"SKIP {p.name}: {exc}", flush=True)
            # Never sneak a failed MHCLO asset through the standalone OBJ path.
            paired.add(p.with_suffix(".obj"))
    yield from locations
    for p in sorted(root.rglob("*.obj")):
        rel = p.relative_to(root).as_posix()
        if not (HAIR_DIR.search(rel) or HATS.search(rel)):
            continue
        p = safe_path(p, within=root)
        if p not in paired:
            hat = HATS.search(rel)
            yield p, None, p.stem, None, {}, "hats" + hat[1] if hat else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=PATHS.cleanroom_root / SOURCE_NAMES[1])
    ap.add_argument("--output", type=Path, default=PATHS.cleanroom_processed)
    ap.add_argument("--base-obj", type=Path, required=True)
    ap.add_argument("--base-sha256", required=True)
    ap.add_argument("--asset-review", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="Limit successful hair conversions; still catalog all approved hats")
    args = ap.parse_args()
    if args.limit < 0:
        ap.error("--limit cannot be negative")
    root, out = safe_path(args.root), safe_path(args.output)
    base_path = safe_path(args.base_obj, within=root)
    base_ev = evidence(base_path, root, "scalp")
    if base_path.name.casefold() != "base.obj" or base_ev["sha256"] != args.base_sha256.casefold():
        raise PermissionError("Neutral CC0 base mesh SHA-256 mismatch")
    for key, vals in declarations([base_path]).items():
        if key.startswith("license") and any(normalize_cc(v) != "CC0-1.0" for v in vals):
            raise PermissionError("MHCLO basemesh must be reviewed CC0")
    base, _, _ = read_obj(base_path)
    center, tree = head_geometry(base)
    base_credit = credit("MakeHuman neutral HM08 basemesh", "MakeHuman Community", "https://github.com/makehumancommunity/mpfb2",
                         "CC0-1.0", "Used only as the neutral fit and cranial coordinate reference.")
    review, review_ev = {}, []
    if args.asset_review is not None:
        p = safe_path(args.asset_review)
        review = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(review, dict):
            raise ValueError("Asset review must be an object keyed by root-relative OBJ paths")
        review_ev = [evidence(p, p.parent, "license")]
    catalog, count = [], 0
    for obj, mhclo, title, mapping, scales, hat in discovered(root):
        if obj == base_path or (not hat and args.limit and count >= args.limit):
            continue
        try:
            inputs, spdx, attr = checked_asset(root, obj, mhclo, review, hat or "hair01")
            v, f, uv = read_obj(obj)
            if mapping is not None:
                v, _ = fit(v, mapping, scales, base)
            p = frame(v)-center
            if hat:
                if tree.query(p)[0].min() > .075:
                    raise ValueError("Accessory does not align to the neutral head")
                catalog.append(dict(pack=hat, asset=title, attribution=attr, inputs=inputs + review_ev,
                                    mesh_vertices=len(p), mesh_faces=len(f), bbox_m=[p.min(0).tolist(), p.max(0).tolist()],
                                    fit="hm08-mhclo" if mapping is not None else "native-obj", aligned=True))
                continue
            f, flow, locks, uv = uv_hair_labels(p, f, uv, lambda points: tree.query(points)[0])
            used, remapped = np.unique(f, return_inverse=True)
            sample = mesh_sample(p[used], remapped.reshape(-1, 3), flow, locks, np.zeros(3), .095, uv_corners=uv)
        except (OSError, PermissionError, ValueError, KeyError, IndexError, TypeError) as exc:
            print(f"SKIP {obj.name}: {exc}", flush=True)
            continue
        key = inputs[0]["sha256"][:20]
        name = f"02-{key}-clean.npz"
        print(publish_sample(out, name, sample, source=SOURCE_NAMES[1], group=key, variant="clean", license_spdx=spdx,
                             inputs=inputs+[base_ev]+review_ev, attribution=[attr, base_credit]), flush=True)
        count += 1
    print(f"Converted {count} hair meshes, cataloged {len(catalog)} aligned accessories")
    if catalog:
        catalog_path = safe_path(out / "P1_ACCESSORY_CATALOG.json", within=out)
        report = dict(version=1, axes="+X forward, +Z up", units="metres", origin_makehuman_canonical_m=center.tolist(),
                      base=base_ev, base_attribution=base_credit, entries=catalog)
        blob = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode()
        if catalog_path.exists() and catalog_path.read_bytes() != blob:
            raise PermissionError("Refusing to overwrite an existing P1 accessory catalog; use a fresh output")
        out.mkdir(parents=True, exist_ok=True)
        if not catalog_path.exists():
            atomic_write(catalog_path, blob)
    if not count and not catalog:
        raise SystemExit("No verified MPFB hair or hats converted")


if __name__ == "__main__":
    main()

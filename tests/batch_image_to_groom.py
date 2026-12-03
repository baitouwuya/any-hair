r"""Batch benchmark runner: 2D hairstyle images -> Tripo isolated 3-view + P2 GLB -> Blender any_hair -> summary grids.

Usage:
    python tests/batch_image_to_groom.py \
        --inputs D:\Staging\mesh-to-groom\TestSet-12\inputs \
        --work D:\Staging\mesh-to-groom\TestSet-12\work \
        --out D:\Output\3D\MeshToGroom-TestSet12 \
        --installed --workers 2

Resumable by default: existing front/left/back PNGs, model.glb, and Preview_*.png are skipped unless
--force-tripo or --force-groom is passed. Use --skip-tripo --force-groom to re-benchmark an existing
set of GLBs against a newer any_hair version at zero Tripo credit cost.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

def _default_blender_exe() -> Path:
    candidates: list[Path] = []
    if os.environ.get("BLENDER_EXE"):
        candidates.append(Path(os.environ["BLENDER_EXE"]))
    if sys.platform == "darwin":
        candidates.extend([
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path.home() / "Applications" / "Blender.app" / "Contents" / "MacOS" / "Blender",
        ])
    elif sys.platform == "win32":
        candidates.append(Path(r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe"))
    which_blender = shutil.which("blender")
    if which_blender:
        candidates.append(Path(which_blender))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    return Path(r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe")


BLENDER_EXE = _default_blender_exe()
RENDER_HELPER = Path(__file__).resolve().with_name("_batch_render_one.py")

FRONT_PROMPT = (
    "Use image[1] as the hairstyle reference. Render ONE orthographic STRAIGHT FRONT view of the isolated HAIR "
    "WIG ALONE on a pure flat RGB 255 255 255 white outer background. Completely erase the entire character "
    "(no face, eyes, ears, skin, neck, hands, clothing, mannequin, background, or drop shadow) AND completely "
    "erase ALL headwear/accessories (no headbands, hats, ribbons, bows, hairpins, clips, or flowers) so PURE "
    "HAIR ONLY remains. Keep the exact hairstyle silhouette, bangs, face-framing side locks, parting, "
    "waves/curls, ponytails/twintails/braids/buns, and natural hair color/gradient. Stand the hair upright "
    "facing straight forward (even if image[1] is tilted, lying down, or viewed from behind, reconstruct the "
    "clean upright front view consistent with image[1]'s hairstyle). CRITICAL INTERIOR DEPTH RULE: Do NOT leave "
    "a flat white oval face cutout or blank white hole in the middle of the hair! Because this is a real 3D "
    "hollow wig whose back hair completely closes behind the absent head, looking through the open front face "
    "space MUST reveal the darker, deeply shadowed interior strands of the back hair cap and flowing rear hair "
    "continuously filling behind the face opening down to the back hair hem (pure white background is ONLY "
    "visible outside the outer hair silhouette and below the rear hair hem). Crisp cohesive sculpted 3D hair "
    "locks suitable for multi-view 3D reconstruction, centered upright on 2048x2048 pure white canvas, one "
    "view only."
)

LEFT_PROMPT = (
    "image[1] is the approved orthographic FRONT view of this standalone isolated wig. Rotate this exact same "
    "isolated wig 90 degrees around its vertical axis to render ONE TRUE ORTHOGRAPHIC LEFT SIDE PROFILE facing "
    "IMAGE LEFT (the absent nose points IMAGE LEFT). Straight-on orthographic profile, NOT three-quarter. "
    "PURE HAIR ONLY on pure flat RGB 255 255 255 white (no face, ears, neck, skin, mannequin, ornaments, or "
    "shadow). Match the exact hair color, gradient, top crown height, nape height, and bottom tip height of "
    "image[1]: show the front bangs and cheek/side lock at IMAGE LEFT, smooth rounded cranial cap on top, "
    "and any rear hair, buns, braids, or ponytails aligned in true side profile depth. Crisp cohesive sculpted "
    "hair locks on 2048x2048 pure white canvas, one view only."
)

BACK_PROMPT = (
    "image[1] is the approved orthographic FRONT view of this standalone isolated wig. Rotate this exact same "
    "isolated wig 180 degrees around its vertical axis to render ONE ORTHOGRAPHIC STRAIGHT BACK view. "
    "PURE HAIR ONLY on pure flat RGB 255 255 255 white (no face, neck, ears, mannequin, ornaments, or shadow). "
    "Camera sees ONLY the back of the wig: a completely closed, continuous rear cranial hair cap (NO face "
    "opening, NO white hole in the back of the head) matching image[1]'s exact hair color, gradient, top height, "
    "hem/nape height, and any left-right mirrored buns, braids, twin-tails, or flowing waves down to the exact "
    "same bottom height. Crisp cohesive sculpted hair locks on 2048x2048 pure white canvas, one view only."
)


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def extract_hair_colors(front_png: Path) -> dict[str, Any]:
    """Sample median root/mid/tip hair colors from isolated white-background front.png."""
    im = Image.open(front_png).convert("RGB")
    im.thumbnail((512, 512), Image.Resampling.BILINEAR)
    w, h = im.size
    px = im.load()

    ys_rgb: list[tuple[int, int, int, int]] = []
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            # Exclude pure white background and near-white anti-aliasing halo
            if min(r, g, b) < 238 or (max(r, g, b) - min(r, g, b)) > 14:
                ys_rgb.append((y, r, g, b))

    if len(ys_rgb) < 50:
        default = [0.18, 0.14, 0.13]
        return {"root_linear": [0.10, 0.08, 0.075], "mid_linear": default, "tip_linear": [0.24, 0.19, 0.17]}

    y_min = min(p[0] for p in ys_rgb)
    y_max = max(p[0] for p in ys_rgb)
    span = max(1, y_max - y_min)

    def _band_median(lo: float, hi: float, gain: float) -> tuple[list[int], list[float]]:
        band = [p for p in ys_rgb if lo <= (p[0] - y_min) / span <= hi]
        if len(band) < 20:
            band = ys_rgb
        rs = sorted(p[1] for p in band)
        gs = sorted(p[2] for p in band)
        bs = sorted(p[3] for p in band)
        m = len(band) // 2
        srgb = [rs[m], gs[m], bs[m]]
        lin = [round(max(0.004, min(0.95, _srgb_to_linear(c / 255.0) * gain)), 5) for c in srgb]
        return srgb, lin

    r_srgb, r_lin = _band_median(0.05, 0.36, 0.78)
    m_srgb, m_lin = _band_median(0.32, 0.72, 1.00)
    t_srgb, t_lin = _band_median(0.68, 0.96, 1.08)
    return {
        "root_srgb": r_srgb,
        "mid_srgb": m_srgb,
        "tip_srgb": t_srgb,
        "root_linear": r_lin,
        "mid_linear": m_lin,
        "tip_linear": t_lin,
    }


def _find_tripo_cmd() -> list[str]:
    exe = shutil.which("tripo.cmd") or shutil.which("tripo")
    if exe:
        return [exe]
    ps1 = Path(r"D:\Environments\Node\global\tripo.cmd")
    if ps1.exists():
        return [str(ps1)]
    raise FileNotFoundError("tripo CLI not found in PATH")


def _run_tripo_with_retry(cmd: list[str], log_path: Path, max_attempts: int = 8) -> dict[str, Any]:
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        log_path.write_text(f"CMD: {cmd}\nRC: {proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}\n", encoding="utf-8")

        data = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass

        if proc.returncode == 0 and isinstance(data, dict) and data.get("status") == "success":
            return data

        err_blob = (stdout + "\n" + stderr).lower()
        retryable = (
            proc.returncode == 9
            or "429" in err_blob
            or "concurrency limit" in err_blob
            or "rate" in err_blob
            or "timeout" in err_blob
            or "econnreset" in err_blob
        )
        last_err = f"rc={proc.returncode} {stdout[:300]} {stderr[:200]}"
        if not retryable or attempt == max_attempts:
            raise RuntimeError(f"Tripo failed after {attempt} attempt(s): {last_err}")
        sleep_s = min(60.0, 8.0 * attempt + random.uniform(1.0, 5.0))
        print(f"  [retry {attempt}/{max_attempts}] Tripo rate/concurrency wait {sleep_s:.1f}s...", flush=True)
        time.sleep(sleep_s)
    raise RuntimeError(last_err)


def _normalize_input_png(src: Path, dst: Path) -> Path:
    im = Image.open(src)
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(bg, rgba).convert("RGB")
    comp.save(dst, "PNG")
    return dst


def run_tripo_for_item(item_name: str, src_img: Path, item_dir: Path, force_tripo: bool, views: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    item_dir.mkdir(parents=True, exist_ok=True)
    tripo = _find_tripo_cmd()

    norm_in = item_dir / "input.png"
    if force_tripo or not norm_in.exists():
        _normalize_input_png(src_img, norm_in)

    front_png = item_dir / "front.png"
    if force_tripo or not front_png.exists():
        print(f"[{item_name}] Tripo front view...", flush=True)
        res = _run_tripo_with_retry(
            tripo + [
                "generate", "image-to-image", str(norm_in),
                "--model", "chat_image_2.5_sunburst",
                "-p", "quality=high",
                "--prompt", FRONT_PROMPT,
                "-o", str(item_dir / "gen_front"),
                "--name", f"ts12-{item_name}-front",
                "--json", "--yes", "--no-open",
            ],
            item_dir / "tripo_front.log",
        )
        shutil.copy2(Path(res["output_dir"]) / "generated_image.png", front_png)

    view_files = [front_png]
    if views >= 3:
        left_png = item_dir / "left.png"
        if force_tripo or not left_png.exists():
            print(f"[{item_name}] Tripo left view...", flush=True)
            res = _run_tripo_with_retry(
                tripo + [
                    "generate", "image-to-image", str(front_png),
                    "--model", "chat_image_2.5_sunburst",
                    "-p", "quality=high",
                    "--prompt", LEFT_PROMPT,
                    "-o", str(item_dir / "gen_left"),
                    "--name", f"ts12-{item_name}-left",
                    "--json", "--yes", "--no-open",
                ],
                item_dir / "tripo_left.log",
            )
            shutil.copy2(Path(res["output_dir"]) / "generated_image.png", left_png)

        back_png = item_dir / "back.png"
        if force_tripo or not back_png.exists():
            print(f"[{item_name}] Tripo back view...", flush=True)
            res = _run_tripo_with_retry(
                tripo + [
                    "generate", "image-to-image", str(front_png),
                    "--model", "chat_image_2.5_sunburst",
                    "-p", "quality=high",
                    "--prompt", BACK_PROMPT,
                    "-o", str(item_dir / "gen_back"),
                    "--name", f"ts12-{item_name}-back",
                    "--json", "--yes", "--no-open",
                ],
                item_dir / "tripo_back.log",
            )
            shutil.copy2(Path(res["output_dir"]) / "generated_image.png", back_png)
        view_files = [front_png, left_png, back_png]

    model_glb = item_dir / "model.glb"
    p2_preview = item_dir / "p2_preview.png"
    if force_tripo or not model_glb.exists():
        print(f"[{item_name}] Tripo P2 3D model ({len(view_files)} view(s))...", flush=True)
        subcmd = "multiview-to-model" if len(view_files) >= 2 else "image-to-model"
        res = _run_tripo_with_retry(
            tripo + [
                "generate", subcmd, *(str(v) for v in view_files),
                "--model", "P2-20260801",
                "-p", "texture=true",
                "-p", "pbr=true",
                "-p", "face_limit=50000",
                "-p", "orientation=align_image",
                "-p", "texture_quality=detailed",
                "-p", "texture_version=v3.5-20260815",
                "-o", str(item_dir / "gen_p2"),
                "--name", f"ts12-{item_name}-p2",
                "--json", "--yes", "--no-open",
            ],
            item_dir / "tripo_p2.log",
        )
        shutil.copy2(Path(res["model_file"]), model_glb)
        prev_src = Path(res["output_dir"]) / "preview.png"
        if prev_src.exists():
            Image.open(prev_src).convert("RGBA").save(p2_preview, "PNG")

    colors = extract_hair_colors(front_png)
    (item_dir / "hair_colors.json").write_text(json.dumps(colors, indent=2), encoding="utf-8")
    return {"tripo_seconds": round(time.perf_counter() - t0, 2), "colors": colors}


def run_groom_for_item(
    item_name: str,
    item_dir: Path,
    installed: bool,
    shader: str,
    size: int,
    samples: int,
    strands: int,
    force_groom: bool,
    auto_budget: bool = False,
) -> dict[str, Any]:
    groom_dir = item_dir / "groom"
    required = [groom_dir / f"Preview_{v}.png" for v in ("Front", "ThreeQuarter", "Side", "Back")] + [
        groom_dir / "Detail_Roof.png",
        groom_dir / "solve.json",
    ]
    if not force_groom and all(p.exists() for p in required):
        return json.loads((groom_dir / "solve.json").read_text(encoding="utf-8"))

    groom_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BLENDER_EXE),
        "--background",
        "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(RENDER_HELPER),
        "--",
        str(item_dir / "model.glb"),
        str(groom_dir),
        "--shader", shader,
        "--size", str(size),
        "--samples", str(samples),
        "--strands", str(strands),
    ]
    colors_json = item_dir / "hair_colors.json"
    if colors_json.exists():
        cmd += ["--colors-json", str(colors_json)]
    if installed:
        cmd.append("--installed")
    if auto_budget:
        cmd.append("--auto-budget")

    print(f"[{item_name}] Blender any_hair solve & render...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (groom_dir / "blender.log").write_text(
        f"CMD: {cmd}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        raise RuntimeError(f"Blender failed for {item_name} (rc={proc.returncode}):\n{tail}")
    stats = json.loads((groom_dir / "solve.json").read_text(encoding="utf-8"))
    stats["blender_total_seconds"] = round(time.perf_counter() - t0, 2)
    return stats


def _load_thumb(path: Path, cell: int, bg=(120, 124, 130)) -> Image.Image:
    canvas = Image.new("RGB", (cell, cell), bg)
    if not path.exists():
        d = ImageDraw.Draw(canvas)
        d.text((14, cell // 2 - 8), "MISSING", fill=(255, 110, 110))
        return canvas
    im = Image.open(path).convert("RGBA")
    bg_im = Image.new("RGBA", im.size, (*bg, 255))
    rgb = Image.alpha_composite(bg_im, im).convert("RGB")
    rgb.thumbnail((cell, cell), Image.Resampling.LANCZOS)
    ox = (cell - rgb.width) // 2
    oy = (cell - rgb.height) // 2
    canvas.paste(rgb, (ox, oy))
    return canvas


def build_summary_boards(items: list[str], work_dir: Path, out_dir: Path, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cell = 384
    header_h = 44
    cols = [
        ("Input", lambda d: d / "input.png", (245, 245, 245)),
        ("Isolated Front", lambda d: d / "front.png", (255, 255, 255)),
        ("Tripo P2 3D", lambda d: d / "p2_preview.png", (235, 238, 242)),
        ("Groom Front", lambda d: d / "groom" / "Preview_Front.png", (120, 124, 130)),
        ("Groom 3/4", lambda d: d / "groom" / "Preview_ThreeQuarter.png", (120, 124, 130)),
        ("Groom Back", lambda d: d / "groom" / "Preview_Back.png", (120, 124, 130)),
    ]

    for part_idx, chunk in enumerate((items[:6], items[6:]), start=1):
        if not chunk:
            continue
        w = len(cols) * cell
        h = header_h + len(chunk) * cell
        board = Image.new("RGB", (w, h), (26, 28, 32))
        draw = ImageDraw.Draw(board)
        for ci, (label, _, _) in enumerate(cols):
            draw.text((ci * cell + 14, 14), label, fill=(240, 244, 250))
        for ri, name in enumerate(chunk):
            item_dir = work_dir / name
            y0 = header_h + ri * cell
            for ci, (_, getter, bg) in enumerate(cols):
                thumb = _load_thumb(getter(item_dir), cell, bg=bg)
                board.paste(thumb, (ci * cell, y0))
            info = report.get(name, {})
            status = info.get("status", "unknown")
            solve_s = info.get("groom", {}).get("solve_seconds", "?")
            axis = info.get("groom", {}).get("detected_front_axis", "?")
            tag = f"{name} | {status} | {axis} | {solve_s}s"
            draw.rectangle((4, y0 + 4, 330, y0 + 30), fill=(15, 18, 24))
            draw.text((10, y0 + 10), tag, fill=(130, 255, 160) if status == "ok" else (255, 120, 120))
        board.save(out_dir / f"Summary_Grid_Part{part_idx}.png", "PNG")

    # Roof close-up 4x3 grid
    rc_cols = 4
    rc_rows = (len(items) + rc_cols - 1) // rc_cols
    roof_board = Image.new("RGB", (rc_cols * cell, rc_rows * cell), (26, 28, 32))
    rdraw = ImageDraw.Draw(roof_board)
    for idx, name in enumerate(items):
        r, c = divmod(idx, rc_cols)
        thumb = _load_thumb(work_dir / name / "groom" / "Detail_Roof.png", cell, bg=(120, 124, 130))
        roof_board.paste(thumb, (c * cell, r * cell))
        rdraw.rectangle((c * cell + 4, r * cell + 4, c * cell + 120, r * cell + 30), fill=(15, 18, 24))
        rdraw.text((c * cell + 10, r * cell + 10), f"{name} Roof", fill=(255, 230, 90))
    roof_board.save(out_dir / "Summary_Roof_Grid.png", "PNG")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True, help="Directory containing test images (e.g. ex01.png..ex12.png)")
    ap.add_argument("--work", type=Path, required=True, help="Working directory for Tripo views, GLBs, and per-item grooms")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for summary boards and report.json")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of item stems (e.g. ex01 ex02)")
    ap.add_argument("--views", type=int, default=3, choices=(1, 3), help="1 (front only) or 3 (front+left+back, default)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent Tripo workers (keep <=2 to avoid 429 limits)")
    ap.add_argument("--installed", action="store_true", help="Use installed Blender 5.3 Extension bl_ext.user_default.any_hair")
    ap.add_argument("--shader", default="CUSTOM_GRADIENT")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--strands", type=int, default=48000)
    ap.add_argument("--auto-budget", action="store_true", help="Enable geometry-driven Auto Budget scaling")
    ap.add_argument("--skip-tripo", action="store_true")
    ap.add_argument("--skip-groom", action="store_true")
    ap.add_argument("--force-tripo", action="store_true")
    ap.add_argument("--force-groom", action="store_true")
    args = ap.parse_args()

    imgs = sorted(
        p for p in args.inputs.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if args.only:
        allow = set(args.only)
        imgs = [p for p in imgs if p.stem in allow]
    if not imgs:
        raise SystemExit(f"No images found in {args.inputs}")

    items = [p.stem for p in imgs]
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {name: {"input": str(p), "status": "pending"} for name, p in zip(items, imgs)}

    def _save_report() -> None:
        (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.skip_tripo:
        print(f"=== Stage 1 & 2: Tripo 3D reconstruction ({len(imgs)} images, workers={args.workers}, views={args.views}) ===", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(run_tripo_for_item, p.stem, p, args.work / p.stem, args.force_tripo, args.views): p.stem
                for p in imgs
            }
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    report[name]["tripo"] = fut.result()
                    report[name]["status"] = "tripo_ok"
                    print(f"[OK] {name} Tripo done ({report[name]['tripo']['tripo_seconds']}s)", flush=True)
                except Exception as exc:
                    report[name]["status"] = "tripo_failed"
                    report[name]["error"] = str(exc)
                    print(f"[FAIL] {name} Tripo error: {exc}", flush=True)
                _save_report()

    if not args.skip_groom:
        print(f"=== Stage 3: Blender any_hair batch solve & render ({len(imgs)} items) ===", flush=True)
        for p in imgs:
            name = p.stem
            item_dir = args.work / name
            if not (item_dir / "model.glb").exists():
                report[name]["status"] = "missing_glb"
                continue
            try:
                stats = run_groom_for_item(
                    name, item_dir, args.installed, args.shader, args.size, args.samples, args.strands, args.force_groom, args.auto_budget
                )
                report[name]["groom"] = stats
                report[name]["status"] = "ok"
                print(
                    f"[OK] {name} groom solved in {stats['solve_seconds']}s "
                    f"(front={stats['detected_front_axis']}, ribbons={stats['source_ribbons']})",
                    flush=True,
                )
            except Exception as exc:
                report[name]["status"] = "groom_failed"
                report[name]["error"] = str(exc)
                print(f"[FAIL] {name} groom error: {exc}", flush=True)
            _save_report()

    print("=== Stage 4: Building summary contact sheets ===", flush=True)
    build_summary_boards(items, args.work, args.out, report)
    _save_report()
    ok = sum(1 for v in report.values() if v.get("status") == "ok")
    print(f"=== BATCH COMPLETE: {ok}/{len(items)} succeeded | Boards in {args.out} ===", flush=True)


if __name__ == "__main__":
    main()

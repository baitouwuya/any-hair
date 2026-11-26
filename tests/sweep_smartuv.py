"""Render and assemble an auditable Smart UV TestSet-12 sweep.

Run with standalone Python. Pillow is only needed for the review boards.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


MODELS = tuple(f"ex{i:02d}" for i in range(1, 13))
VIEWS = (
    ("Front", "clay_front.png", "Preview_Front.png"),
    ("Back", "clay_back.png", "Preview_Back.png"),
    ("3/4", "clay_three_quarter.png", "Preview_ThreeQuarter.png"),
    ("Roof", "clay_roof.png", "Detail_Roof.png"),
)
RUNNER = Path(__file__).with_name("render_v310_smartuv.py").resolve()


def run_model(name, args):
    inputs = sorted((args.inputs / name / "tripo-out").glob("*/model.glb"))
    if len(inputs) != 1:
        raise ValueError(f"{name}: expected one Smart UV GLB, found {inputs}")
    output = args.output / name
    output.mkdir(exist_ok=True)
    scratch = args.output / ".runtime" / name
    scratch.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, TEMP=str(scratch), TMP=str(scratch),
                       BLENDER_USER_RESOURCES=str(scratch), PYTHONDONTWRITEBYTECODE="1")
    command = [str(args.blender), "-b", "--factory-startup", "-t", str(args.threads),
               "--python-exit-code", "1", "--python", str(RUNNER), "--", str(inputs[0]), str(output),
               "--strands", "24000", "--points", "40", "--size", "384", "--shader", "SOURCE_TEXTURE"]
    with (output / "blender.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=RUNNER.parents[1],
                       env=environment, check=True)
    stats = read_result(args.output, name)
    print(f"{name}: {stats['solve_seconds']:.2f}s, {stats['curve_count']} strands", flush=True)


def read_result(output, name):
    folder = output / name
    stats = json.loads((folder / "solve.json").read_text(encoding="utf-8"))
    if not (stats["smart_uv_clean"] and stats["curve_count"] == 24000 and
            stats["effective_points_per_strand"] == 40 and stats["shader_mode"] == "SOURCE_TEXTURE"):
        raise ValueError(f"{name}: render does not meet the Smart UV sweep settings")
    if not all((folder / file).is_file() for _, _, file in VIEWS):
        raise ValueError(f"{name}: missing required render")
    return stats


def build_boards(output, clay):
    from PIL import Image, ImageDraw, ImageFont

    tile, gutter, block_label = 186, 5, 18
    block_width = 8 * (tile + gutter) + gutter
    block_height = tile + block_label + 2 * gutter
    for part, names in enumerate((MODELS[:6], MODELS[6:]), 1):
        board = Image.new("RGB", (block_width, 34 + len(names) * block_height), "#1d2228")
        draw = ImageDraw.Draw(board)
        title_font = ImageFont.load_default(size=17)
        font = ImageFont.load_default(size=12)
        draw.text((gutter + 1, 8), f"TESTSET-12  /  PART {part}    GT CLAY | v3.2",
                  font=title_font, fill="#f4f7fc")
        for row, name in enumerate(names):
            top = 34 + row * block_height
            for column, (view, target, groom) in enumerate(VIEWS):
                x = 2 * column * (tile + gutter) + gutter
                draw.text((x + 2, top), f"{name}  /  {view}   GT CLAY | v3.2", font=font, fill="#c8d0da")
                for i, path in enumerate((clay / name / target, output / name / groom)):
                    with Image.open(path) as image:
                        if i and image.size != (384, 384):
                            raise ValueError(f"{path}: expected a 384px square")
                        thumb = image.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                        board.paste(thumb, (x + i * (tile + gutter), top + block_label))
        board.save(output / f"v320_testset12_part{part}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--clay", type=Path, help="Produce the two review boards and summary; requires all 12 renders.")
    args = parser.parse_args()
    args.inputs, args.output = args.inputs.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.blender:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda name: run_model(name, args), args.models))
    if args.clay:
        results = {name: read_result(args.output, name) for name in MODELS}
        build_boards(args.output, args.clay)
        summary = dict(models=results, settings=dict(strands=24000, points=40, size=384,
                                                     shader="SOURCE_TEXTURE", denoised=True),
                       views=[view for view, _, _ in VIEWS])
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    elif not args.blender:
        parser.error("pass --blender to render or --clay to assemble the completed sweep")


if __name__ == "__main__":
    main()

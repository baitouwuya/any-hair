"""Argument parsing and the JSON or human-readable CLI protocol."""

from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
import traceback

from . import __version__
from . import commands
from .export_io import ALPHA_MODES, json_bytes
from .model import CliError, ExitCode


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("invalid_arguments", ExitCode.USAGE, message,
                       hint="Run anyhair <command> --help for supported arguments.")


def _json_option(parser):
    # With no child default, a flag consumed by the root parser survives merging.
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="Print one machine-readable JSON document to stdout.")


def _input_options(parser):
    parser.add_argument("input_path", metavar="INPUT", help="Source polygon hair mesh.")
    parser.add_argument("--head", dest="head_path", metavar="PATH", help="Optional collision head mesh in the same world space.")
    parser.add_argument("--up-axis", type=str.lower, choices=("auto", "y", "z"), default="auto", help="Authored input up axis.")
    parser.add_argument("--scale", type=float, metavar="METERS", help="Meters per world unit. By default use the input's unit convention.")
    parser.add_argument("--backend", choices=commands.BACKENDS, default="auto", help="Geometry import and export backend.")
    parser.add_argument("--blender", metavar="PATH", help="Path to the Blender executable.")


def _solve_options(parser, *, sampling=True):
    parser.add_argument("--native-lib", metavar="PATH", help="Path to the AnyHair native shared library.")
    parser.add_argument("--preset", help="Apply an addon preset before explicit parameters.")
    params = parser.add_mutually_exclusive_group()
    params.add_argument("--params-json", metavar="JSON", help="Read solver parameters from a JSON object.")
    params.add_argument("--params-file", metavar="PATH", help="Read solver parameters from a UTF-8 JSON file.")
    if sampling:
        parser.add_argument("--strand-count", type=int, metavar="COUNT", help="Set the native strand budget.")
        parser.add_argument("--points-per-curve", type=int, metavar="COUNT", help="Set the native CV budget per curve.")
    parser.add_argument("--front-axis", type=str.upper, metavar="AXIS", help="Set the front axis in canonical world space.")
    parser.add_argument("--parting", type=str.upper, metavar="MODE", help="Set the parting mode.")
    parser.add_argument("--flow-mode", type=str.upper, metavar="MODE", help="Set native flow precision.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the plan without solving.")
    parser.add_argument("--manifest", dest="manifest_path", metavar="PATH", help="Write a JSON manifest with output SHA-256 digests.")


def _cards_options(parser):
    parser.add_argument("--style", type=str.upper, metavar="STYLE", help="Cards style. Use ANIME or REALISTIC for v2, or ARCH, VFOLD or FLAT for v1.")
    parser.add_argument("--cards-abi", type=int, choices=(1, 2), default=2, help="Native cards ABI version.")
    parser.add_argument("--alpha-mode", type=str.upper, choices=ALPHA_MODES, default="MASK", help="glTF material alpha mode.")
    parser.add_argument("--alpha-cutoff", type=float, default=0.5, help="Mask threshold in [0, 1].")
    parser.add_argument("--export-atlas-pngs", action="store_true", help="Also write standalone atlas PNGs.")
    parser.add_argument("--export-motion-rig", action="store_true", help="Write the available cards v2 motion data as JSON.")


def build_parser():
    parser = _Parser(prog="anyhair", description="Convert polygon hair meshes to volumetric grooms (Hair Cards in development).", allow_abbrev=False)
    _json_option(parser)
    parser.add_argument("--version", action="version", version=f"anyhair {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add(name, help):
        child = subparsers.add_parser(name, help=help, description=help, allow_abbrev=False)
        _json_option(child)
        return child

    doctor = add("doctor", "Check the native library, Blender and optional dependencies.")
    doctor.add_argument("--native-lib", metavar="PATH", help="Path to the AnyHair native shared library.")
    doctor.add_argument("--blender", metavar="PATH", help="Path to the Blender executable.")
    presets = add("presets", "List the addon presets and their native settings.")
    presets.add_argument("target", nargs="?", default="all", choices=("all", "groom"))
    schema = add("schema", "Describe command options, solver parameter types and exit codes.")
    schema.add_argument("schema_command", nargs="?", default="all", choices=("all", *commands.COMMANDS))
    _input_options(add("inspect", "Report geometry, topology and hair-readiness diagnostics."))
    groom = add("groom", "Solve and export a volumetric groom.")
    _input_options(groom)
    groom.add_argument("output_path", nargs="?", metavar="OUTPUT", help="Output filename or directory (or pass -o/--output).")
    groom.add_argument("-o", "--output", dest="output_option", metavar="OUTPUT", help="Output filename or directory.")
    groom.add_argument("--format", dest="formats", action="append", metavar="FORMAT",
                       help=f"Export format ({', '.join(commands.GROOM_FORMATS)}). Repeat or separate names with commas.")
    _solve_options(groom, sampling=True)
    convert = add("convert", "Solve and write a deliverable directory and manifest.")
    _input_options(convert)
    convert.add_argument("output_dir", nargs="?", metavar="OUTPUT_DIR", help="Directory for the requested deliverables (or pass -o/--output).")
    convert.add_argument("-o", "--output", dest="output_option", metavar="OUTPUT_DIR", help="Directory for the requested deliverables.")
    convert.add_argument("--target", choices=commands.TARGETS, default="groom", help="Asset type to generate (Hair Cards in development).")
    convert.add_argument("--groom-format", dest="groom_formats", action="append", metavar="FORMAT",
                         help="Groom format. Repeat or separate names with commas.")
    convert.add_argument("--format", dest="target_formats", action="append", metavar="FORMAT",
                         help="Export format for the groom target.")
    convert.add_argument("--groom-preset", metavar="NAME", help="Preset for the groom target.")
    _solve_options(convert)
    return parser


def parser_options():
    parser = build_parser()
    subcommands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    commands = {}
    for name, subcommand in subcommands.choices.items():
        options = []
        for action in subcommand._actions:
            if action.dest == argparse.SUPPRESS:
                continue
            positional = not action.option_strings
            boolean = isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction))
            entry = dict(name=action.dest, flags=action.option_strings, positional=positional,
                         required=action.required, description=action.help or "",
                         type="boolean" if boolean else {int: "integer", float: "number"}.get(action.type, "string"))
            if action.default != argparse.SUPPRESS:
                entry["default"] = action.default
            if action.choices is not None:
                entry["choices"] = list(action.choices)
            if isinstance(action, argparse._AppendAction):
                entry["repeatable"] = True
            options.append(entry)
        commands[name] = dict(description=subcommand.description, options=options)
    return commands


def _read_parameters(inline, file):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate key {key!r}")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"Non-finite JSON number {value}")

    if inline is None and file is None:
        return {}
    try:
        text = Path(file).expanduser().read_text(encoding="utf-8-sig") if file is not None else inline
        result = json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
    except (OSError, ValueError, RecursionError) as exc:
        raise CliError("invalid_params_json", ExitCode.USAGE, f"Cannot read parameters: {exc}",
                       hint="Supply a valid JSON object using --params-json or --params-file.") from exc
    return result


def _dispatch(namespace):
    values = vars(namespace).copy()
    command = values.pop("command")
    values.pop("json", None)
    if command == "schema":
        return commands.cmd_schema(values["schema_command"])
    if command in {"groom", "cards", "convert"}:
        output_key = "output_dir" if command == "convert" else "output_path"
        output_pos = values.get(output_key)
        output_opt = values.pop("output_option", None)
        if output_pos is not None and output_opt is not None:
            raise CliError("invalid_arguments", ExitCode.USAGE,
                           "Specify either the positional output path or -o/--output, not both.",
                           hint="Remove one of the duplicate output paths.")
        resolved_output = output_opt if output_opt is not None else output_pos
        if resolved_output is None:
            raise CliError("invalid_arguments", ExitCode.USAGE,
                           f"Missing required {'OUTPUT_DIR' if command == 'convert' else 'OUTPUT'} path.",
                           hint="Pass a positional output path or -o/--output PATH.")
        values[output_key] = resolved_output
        params = _read_parameters(values.pop("params_json"), values.pop("params_file"))
        flags = {"strand_count": "strand_count", "points_per_curve": "points_per_strand", "front_axis": "front_axis",
                 "parting": "parting_mode", "flow_mode": "flow_precision"}
        overrides = {}
        for dest, key in flags.items():
            value = values.pop(dest, None)
            if value is not None:
                overrides[key] = value
        target = values["target"] if command == "convert" else command
        abi = values.get("cards_abi", 2)
        if command == "convert":
            formats = values.pop("target_formats")
            if formats and target == "both":
                raise CliError("invalid_format_selection", ExitCode.USAGE, "--format requires a single conversion target.",
                               hint="Use --groom-format and --card-format with --target both.")
            if formats:
                key = "groom_formats" if target == "groom" else "card_formats"
                values[key] = [*(values[key] or ()), *formats]
        if command == "convert" and (target == "both" or params.keys() & {"groom", "cards"}):
            active = ("groom", "cards") if target == "both" else (target,)
            for kind in active:
                edits = overrides
                if target == "both" and kind == "cards":
                    edits = {name: value for name, value in overrides.items() if name not in commands._SAMPLING_KEYS}
                if edits or kind in params:
                    params[kind] = commands._parameter_patch(kind, params.get(kind, {}), edits, abi)
        else:
            params = commands._parameter_patch(target, params, overrides, abi)
        values["params"] = params
    return getattr(commands, f"cmd_{command}")(**values)


def _human(command, result):
    if command == "doctor":
        print(f"AnyHair {result['anyhair']} | Python {result['python']} | NumPy {result['numpy']}")
        status = result["native"]
        print(f"Native library {'available' if status['available'] else 'unavailable'} ({status['path'] or 'no path'})")
        for name, abi in status["abi"].items():
            print(f"  {name} ABI {abi['version']}" if abi["ok"] else f"  {name} ABI unavailable")
        blender = result["blender"]
        print(f"Blender {blender['version']} ({blender['path']})" if blender["available"] else "Blender unavailable")
        print("Hair cards: in development")
    elif command == "presets":
        for target, presets in result["presets"].items():
            print(f"{target.capitalize()} presets")
            for name, preset in presets.items():
                print(f"  {name:<8} " + ", ".join(f"{k}={v}" for k, v in preset["params"].items()))
    elif command == "schema":
        print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    else:
        report = result["input"]
        print(f"{report['vertex_count']:,} vertices, {report['triangle_count']:,} triangles, "
              f"{report['uv_coverage']:.0%} UV coverage ({result['input_backend']})")
        for warning in report["warnings"]:
            print(warning, file=sys.stderr)
        if result.get("dry_run"):
            for item in result["plan"]["outputs"]:
                print(f"Would export {item['format']} to {item['path']}")
        for item in result.get("artifacts", ()):
            print(f"Wrote {item['path']} ({item['bytes']:,} bytes)")
        if "manifest_path" in result:
            print(f"Manifest {result['manifest_path']}")


def _json_requested(args):
    for arg in args:
        if arg == "--":
            return False
        if arg == "--json":
            return True
    return False


def _write_json(payload):
    sys.stdout.write(json_bytes(payload).decode("ascii"))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    json_mode = _json_requested(argv)
    command = None
    try:
        captured = io.StringIO()
        try:
            with redirect_stdout(captured) if json_mode else nullcontext():
                args = build_parser().parse_args(argv)
        except SystemExit as exc:
            if json_mode:
                if exc.code != 0:
                    raise CliError("invalid_arguments", ExitCode.USAGE, "Argument parsing failed.") from exc
                _write_json({"ok": True, "help" if any(a in {"--help", "-h"} for a in argv) else "message": captured.getvalue()})
            return int(exc.code)
        command = args.command
        with redirect_stdout(sys.stderr) if json_mode else nullcontext():
            result = _dispatch(args)
        if json_mode:
            _write_json({"ok": True, "command": command, **result})
        else:
            _human(command, result)
        return int(ExitCode.OK)
    except CliError as exc:
        error = exc
    except KeyboardInterrupt:
        error = CliError("interrupted", ExitCode.SOLVE if command in {"groom", "cards", "convert"} else ExitCode.USAGE,
                         "Command interrupted.")
    except Exception as exc:
        if not isinstance(exc, BrokenPipeError):
            traceback.print_exc(file=sys.stderr)
        code = ExitCode.SOLVE if command in {"groom", "cards", "convert"} else ExitCode.INPUT
        error = CliError("unexpected_error", code, str(exc) or type(exc).__name__, details={"type": type(exc).__name__})
    if json_mode:
        _write_json({"ok": False, "error": error.to_dict()})
    else:
        print(f"anyhair: {error.message}", file=sys.stderr)
        if error.hint:
            print(error.hint, file=sys.stderr)
    return int(error.exit_code)

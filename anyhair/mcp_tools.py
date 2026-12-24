"""MCP tool contracts and adapters for the existing AnyHair command pipeline."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
from typing import Any

from . import commands, export_io, import_addon_core
from .model import CardsResult, GroomResult, MeshData
from .preview_render import diagnose

Json = dict[str, Any]
ACTIONS = ('ping', 'get_status', 'list_objects', 'select_source', 'apply_preset', 'set_params',
           'generate_groom', 'generate_cards', 'export_ue', 'export_xgen', 'capture_viewport_preview')
_STRING = {'type': 'string', 'minLength': 1}
_BOOL = {'type': 'boolean'}
_INT = {'type': 'integer'}
_OBJECT = {'type': 'object'}


def _enum(*values: str) -> Json:
    return {'type': 'string', 'enum': list(values)}


def _tool(description: str, properties: Json, *required: str) -> Json:
    return dict(description=description, inputSchema=dict(type='object', properties=properties,
                required=list(required), additionalProperties=False))


_INPUT = dict(input_path=_STRING, part=_STRING, head_mesh=_STRING, up_axis=_enum('auto', 'y', 'z'),
              scale={'type': 'number'}, backend=_enum(*commands.BACKENDS))
_PREVIEW = dict(preview_backend=_enum('software', 'blender'), front_axis=_enum('AUTO', 'POS_X', 'NEG_X', 'POS_Y', 'NEG_Y'))
_SOLVE = dict(**_INPUT, **_PREVIEW, out_dir=_STRING, scalp=_STRING, scalp_mask=_STRING,
              scalp_vertex_group=_STRING, scalp_flip_normals=_BOOL, render_preview=_BOOL,
              preset=_STRING, params=dict(_OBJECT, description='Additional solver fields from anyhair_get_schema.'),
              formats={'type': 'array', 'items': _STRING, 'minItems': 1})
TOOLS = {
    'anyhair_doctor': _tool('Check Python, native ABI, Blender and available I/O formats.', {}),
    'anyhair_list_presets': _tool('List density (groom), head, facial and card presets and lookdev scope.', {}),
    'anyhair_get_schema': _tool('Read CLI options and validated solver parameter schemas.',
                                {'command': _enum('groom', 'cards', 'convert')}, 'command'),
    'anyhair_inspect_mesh': _tool('Inspect geometry, named parts, UVs, colors and bounds in meters.', _INPUT, 'input_path'),
    'anyhair_solve_groom': _tool('Solve and export a head or facial groom. Preset can name a density or head style.',
        dict(**_SOLVE, target_mode=_enum(*commands.GROOM_MODES), hair_style_preset=_STRING, facial_preset=_STRING,
             xgen_scale_mode=dict(_enum(*export_io.XGEN_SCALE_MODES), default='scene',
                                  description='XGen export only. Input scale still controls solver units.'),
             xgen_scale_cm=dict(type='number', exclusiveMinimum=0, description='Required cm per unit in custom mode.'),
             xgen_profile=dict(_enum(*export_io.XGEN_PROFILES), default='guides'),
             strand_count=_INT, points_per_strand=_INT, auto_budget=_BOOL), 'input_path', 'out_dir'),
    'anyhair_solve_cards': _tool('Solve Cards v2 (Beta) with optional authored scalp, triangle budget and square atlas.',
        dict(**_SOLVE, style=_enum('anime', 'realistic'), budget=_INT, atlas_size=_INT,
             export_atlas_pngs=_BOOL, export_motion_rig=_BOOL), 'input_path', 'out_dir'),
    'anyhair_render_preview': _tool('Render a mesh alone or compare to an exported card mesh (output_mesh). '
        'Use render_preview on a solve for in-memory strands or card IDs.',
        dict(_INPUT, **_PREVIEW, backend=_enum('software', 'blender'), input_backend=_enum(*commands.BACKENDS),
             output_mesh=_STRING, out_dir=_STRING, output_path=_STRING), 'input_path'),
    'anyhair_blender_status': _tool('Check the optional localhost Blender bridge.', {'port': _INT}),
    'anyhair_blender_action': _tool('Run a named AnyHair action on the Blender main thread. See docs/mcp_setup.md.',
        dict(port=_INT, action=_enum(*ACTIONS), params=_OBJECT), 'action'),
}


def validate(name: str, arguments: Json) -> None:
    if name not in TOOLS:
        raise ValueError(f'Unknown tool: {name}')
    schema = TOOLS[name]['inputSchema']
    props = schema['properties']
    for key in schema['required']:
        if key not in arguments:
            raise ValueError(f'Missing required argument: {key}')
    types = {'string': (str,), 'integer': (int,), 'number': (int, float), 'object': (dict,),
             'boolean': (bool,), 'array': (list,)}
    for key, value in arguments.items():
        if key not in props:
            raise ValueError(f'Unexpected argument: {key}')
        rule = props[key]
        if type(value) not in types[rule['type']] or value == '':
            raise ValueError(f"Expected {rule['type']} for {key}")
        if 'enum' in rule and value not in rule['enum']:
            raise ValueError(f"{key} must be one of {rule['enum']}")
        if isinstance(value, list) and (not value or not all(isinstance(s, str) and s for s in value)):
            raise ValueError(f'{key} must be a non-empty list of strings')


def _bridge(action: str, params: Json, port: int | None, *, status: bool) -> Json:
    if port is None:
        port = int(os.environ.get('ANYHAIR_BLENDER_BRIDGE_PORT', '9876'))
    if not 1 <= port <= 65535:
        raise ValueError('Invalid bridge port')
    request = dict(jsonrpc='2.0', id=1, method=action, params=params)
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=2) as sock:
            sock.settimeout(3 if status else 125)
            sock.sendall(export_io.json_bytes(request))
            with sock.makefile('rb') as stream:
                line = stream.readline(8 << 20)
            if not line.endswith(b'\n'):
                raise ValueError('Missing or oversized bridge reply')
            response = json.loads(line)
            if not isinstance(response, dict) or response.get('jsonrpc') != '2.0' or response.get('id') != 1:
                raise ValueError('Unexpected bridge response')
            if 'error' in response:
                raise ValueError(str(response['error']))
            if not isinstance(response.get('result'), dict):
                raise ValueError('Expected an object from the bridge')
            return dict(response['result'], connected=True, port=port)
    except (OSError, ValueError) as exc:
        if not status:
            raise
        return dict(connected=False, port=port, error=str(exc), instructions='In Blender open the AnyHair sidebar '
                    'and click Start MCP Bridge, or set ANYHAIR_AUTOSTART_MCP_BRIDGE=1 before launch. Check the port.')


def _solve(target: str, args: Json) -> Json:
    params = dict(args.pop('params', {}))
    preset = args.pop('preset', None)
    backend = args.pop('preview_backend', 'software')
    render = args.pop('render_preview', False)
    formats = args.pop('formats', None)
    args['scalp_path'] = args.pop('scalp', None)
    if 'front_axis' in args:
        params['front_axis'] = args.pop('front_axis')
    if target == 'groom':
        args['groom_formats'] = formats
        registry = import_addon_core('presets')
        if preset and preset.upper().replace('-', '_') in registry.HEAD_PRESETS:
            params['hair_style_preset'] = preset.upper().replace('-', '_')
            preset = None
        for key in ('hair_style_preset', 'facial_preset', 'strand_count', 'points_per_strand', 'auto_budget'):
            if key in args:
                params[key] = args.pop(key)
        if 'facial_preset' in params:
            spec = registry.FACIAL_PRESETS.get(str(params['facial_preset']).upper())
            if spec:
                params['facial_preset'] = spec['cli']
            params.setdefault('groom_mode', 'facial')
        if 'target_mode' in args:
            params['groom_mode'] = args.pop('target_mode')
        if params.get('groom_mode') in ('facial', 'beard') and 'front_axis' in params:
            axis = params.pop('front_axis')
            params['facial_forward_axis'] = next((k for k, v in commands.FACIAL_ENUMS['facial_forward_axis'].items()
                                                  if v == axis), axis)
    else:
        args['card_formats'] = formats
        if 'budget' in args:
            params['triangle_budget'] = args.pop('budget')
        if 'atlas_size' in args:
            params['atlas_width'] = params['atlas_height'] = args.pop('atlas_size')

    def diagnostics(mesh: MeshData, head: MeshData | None,
                    results: dict[str, GroomResult | CardsResult]) -> tuple[Json, bytes | None]:
        return diagnose(mesh, results[target], head, backend=backend if render else None)

    summary = commands.cmd_convert(output_dir=args.pop('out_dir'), target=target, preset=preset,
                                   params=params, diagnostics=diagnostics, **args)
    result = summary['results'][target]
    for key in ('export_geometry_mode', 'export_geometry_mode_by_format', 'unapplied_lookdev_fields'):
        if key in result:
            summary[key] = result[key]
    return summary


def _preview(args: Json) -> Json:
    source_path = Path(args['input_path']).expanduser()
    if 'output_path' in args and 'out_dir' in args:
        raise ValueError('Choose output_path or out_dir, not both')
    folder = Path(args.pop('out_dir', source_path.parent)).expanduser()
    path = export_io._output_path(args.pop('output_path', folder / (source_path.stem + '.preview.png')), '.png')
    backend = args.pop('preview_backend', args.pop('backend', 'software'))
    front = args.pop('front_axis', 'AUTO')
    comparison = args.pop('output_mesh', None)
    target_key = commands._key(path)
    if any(target_key == commands._key(Path(p).expanduser()) for p in (source_path, args['head_path'], comparison) if p):
        raise ValueError('Preview cannot replace an input')
    args['backend'] = args.pop('input_backend', 'auto')
    args.setdefault('scale', 1.)
    args.setdefault('up_axis', 'auto')
    source, head, report = commands._load_inputs(**args, blender=None)
    output = None
    if comparison:
        output, _ = commands._load_one(comparison, args['up_axis'], args['scale'], args['backend'], None)
    qa, png = diagnose(source, output, head, backend=backend, front_axis=front)
    export_io._publish([export_io._bytes(path, png)])
    return dict(report, preview_path=str(path), qa=qa, artifacts=[export_io.build_artifact_entry(path, 'preview', 'png')])


def execute(name: str, arguments: Json) -> Json:
    args = arguments.copy()
    if name == 'anyhair_doctor':
        return commands.cmd_doctor()
    if name == 'anyhair_list_presets':
        return commands.cmd_presets()
    if name == 'anyhair_get_schema':
        return commands.get_schema(**args)
    if name.startswith('anyhair_blender_'):
        return _bridge(args.get('action', 'get_status'), args.get('params', {}), args.get('port'),
                       status=name == 'anyhair_blender_status')
    args['head_path'] = args.pop('head_mesh', None)
    if name == 'anyhair_inspect_mesh':
        report = commands.cmd_inspect(**args)
        mesh = report['input']
        # A bounding box can suggest the narrow axis but cannot disambiguate its sign.
        extent = (mesh['bounds_m'] or {}).get('extents', [0, 0, 0])
        mesh['recommended_front_axis'] = 'NEG_X' if extent[0] < extent[1] else 'NEG_Y'
        mesh['front_axis_hint'] = 'Narrow horizontal axis, negative by convention. Verify sign in the preview.'
        return report
    if name == 'anyhair_render_preview':
        return _preview(args)
    if name in ('anyhair_solve_groom', 'anyhair_solve_cards'):
        return _solve(name.removeprefix('anyhair_solve_'), args)
    raise ValueError(f'Unknown tool: {name}')


def image(path: str) -> Json:
    return dict(type='image', mimeType='image/png', data=base64.b64encode(Path(path).read_bytes()).decode('ascii'))

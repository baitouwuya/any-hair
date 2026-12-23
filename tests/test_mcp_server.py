"""MCP wire, software rasterizer, native integration and Blender thread-boundary tests."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from anyhair import mcp_server as server
from anyhair.mesh_io import load_mesh
from anyhair.model import CardsResult, GroomResult, MeshData
from anyhair.preview_render import diagnose
from tests.test_cli_contract import REPO_ROOT, _has_live_native_dll, _write_groom_fixture, _write_minimal_glb


def request(method, ident=None, **params):
    obj = dict(jsonrpc='2.0', method=method, params=params)
    if ident is not None:
        obj['id'] = ident
    return obj


def handshake(version=server.VERSIONS[0]):
    return [request('initialize', 0, protocolVersion=version, capabilities={}, clientInfo=dict(name='test', version='1')),
            request('notifications/initialized')]


def lines(*messages):
    return b''.join(json.dumps(msg).encode()+b'\n' for msg in messages)


class ProtocolTests(unittest.TestCase):
    def run_stdio(self, argv, messages):
        proc = subprocess.run([sys.executable, '-B', *argv], input=messages, cwd=REPO_ROOT,
                              capture_output=True, timeout=60, check=True)
        self.assertTrue(proc.stdout.endswith(b'\n'))
        replies = []
        for line in proc.stdout.splitlines():
            reply = json.loads(line)
            self.assertEqual(reply['jsonrpc'], '2.0')
            self.assertEqual(set(reply), {'id', 'jsonrpc', 'result' if 'result' in reply else 'error'})
            replies.append(reply)
        return replies, proc.stderr

    def test_subprocess_protocol(self):
        uris = ['anyhair://doctor', 'anyhair://presets', 'anyhair://schema/groom', 'anyhair://schema/cards']
        messages = lines(*handshake(), request('ping', 'ping'), request('tools/list', 2), request('resources/list', 3),
                         *(request('resources/read', 4+i, uri=uri) for i, uri in enumerate(uris)),
                         request('tools/call', 8, name='anyhair_doctor'), request('notifications/cancelled', requestId=8))
        replies, _ = self.run_stdio(['-m', 'anyhair', 'mcp'], messages)
        self.assertEqual([x['id'] for x in replies], [0, 'ping', 2, 3, 4, 5, 6, 7, 8])
        results = [r['result'] for r in replies]
        self.assertEqual(results[0]['protocolVersion'], '2025-06-18')
        self.assertEqual(results[1], {})
        tools = results[2]['tools']
        self.assertEqual(len(tools), 9)
        self.assertTrue(all(t['inputSchema']['type'] == 'object' for t in tools))
        self.assertCountEqual([r['uri'] for r in results[3]['resources']], uris)
        for uri, result in zip(uris, results[4:]):
            block, = result['contents']
            self.assertEqual((block['uri'], block['mimeType']), (uri, 'application/json'))
            self.assertTrue(json.loads(block['text']))
        self.assertIn('native', results[-1]['structuredContent'])

    def test_stray_print_never_reaches_wire(self):
        script = '''from anyhair import commands, mcp_server
orig = commands.cmd_presets
def noisy():
    print('rogue solver print')
    return orig()
commands.cmd_presets = noisy
mcp_server.main()'''
        replies, stderr = self.run_stdio(['-c', script], lines(*handshake(), request('tools/call', 1,
            name='anyhair_list_presets'), request('ping', 2)))
        self.assertIn(b'rogue solver print', stderr)
        self.assertEqual([r['id'] for r in replies], [0, 1, 2])
        self.assertFalse(replies[1]['result']['isError'])

    def test_framed_utf8_and_recovery(self):
        ping = json.dumps(request('ping', 'é'), ensure_ascii=False).encode()
        messages = lines(*handshake('2024-11-05')) + b'not-json\n' + (
            f'Content-Length: {len(ping)}\r\nContent-Type: application/json\r\n\r\n'.encode() + ping)
        messages += lines(request('unknown', 2), request('unknown'), request('resources/read', 3, uri='no'),
                          request('tools/call', 4, name='no'), request('tools/call', 5, name='anyhair_list_presets'),
                          request('tools/call', 6, name='anyhair_inspect_mesh', arguments={'input_path': 'missing.obj'}))
        replies, _ = self.run_stdio(['-m', 'anyhair.mcp_server'], messages)
        self.assertEqual([x['id'] for x in replies], [0, None, 'é', 2, 3, 4, 5, 6])
        self.assertEqual([x['error']['code'] for x in replies if 'error' in x], [-32700, -32601, -32002, -32602])
        self.assertNotIn('structuredContent', replies[-2]['result'])
        self.assertTrue(replies[-1]['result']['isError'])

    def test_negotiation_and_batch_rules(self):
        for version in (*server.VERSIONS, 'unknown'):
            out = io.BytesIO()
            server.serve(io.BytesIO(lines(*handshake(version), [request('ping', 1), request('notifications/test')],
                                          request('ping', False), request('ping', 2))), out)
            init, batch, invalid, ping = map(json.loads, out.getvalue().splitlines())
            expected = version if version in server.VERSIONS else server.VERSIONS[0]
            self.assertEqual(init['result']['protocolVersion'], expected)
            if version == '2025-03-26':
                self.assertEqual(batch, [dict(jsonrpc='2.0', id=1, result={})])
            else:
                self.assertEqual(batch['error']['code'], -32600)
            self.assertEqual(invalid['error']['code'], -32600)
            self.assertEqual(ping['result'], {})


class ToolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hair, self.head, self.cap = _write_groom_fixture(self.root)
        self.inputs = dict(input_path=str(self.hair), head_mesh=str(self.head), out_dir=str(self.root/'qa'),
                           front_axis='NEG_Y')

    def tool(self, suffix, **args):
        result = server.call_tool('anyhair_'+suffix, args)
        text = result['content'][0]['text']
        self.assertFalse(result['isError'], text)
        data = json.loads(text)
        if 'preview_path' in data:
            png = Path(data['preview_path']).read_bytes()
            image = result['content'][1]
            self.assertEqual((image['type'], image['mimeType']), ('image', 'image/png'))
            self.assertEqual(base64.b64decode(image['data'], validate=True), png)
            self.assertEqual(png[:8], b'\x89PNG\r\n\x1a\n')
            width, height = struct.unpack_from('>II', png, 16)
            self.assertLessEqual(max(width, height), 960)
            pixels = zlib.decompress(png[41:-16])
            self.assertEqual(len(pixels), (1+3*width)*height)
            self.assertGreater(len(set(pixels)), 50)
            self.assertEqual(len(data['qa']['silhouette_coverage']), 4)
        return data

    def test_discovery_and_inspection(self):
        doctor = self.tool('doctor')
        self.assertTrue({'native', 'blender', 'formats', 'python'} <= doctor.keys())
        presets = self.tool('list_presets')
        self.assertEqual(set(presets['presets']), {'head', 'facial', 'groom', 'cards'})
        self.assertIn('gn_children', presets['lookdev_scope'])
        for target in ('groom', 'cards', 'convert'):
            self.assertIn(target, self.tool('get_schema', command=target)['commands'])
        mesh = self.tool('inspect_mesh', input_path=str(self.cap))['input']
        self.assertTrue(mesh['has_uvs'])
        self.assertGreater(mesh['triangle_count'], 10)
        self.assertIn('recommended_front_axis', mesh)
        glb = _write_minimal_glb(self.root/'parts.glb', load_mesh(self.cap).positions,
                                 load_mesh(self.cap).indices, named_parts=True)
        self.assertIn('Beard', self.tool('inspect_mesh', input_path=str(glb))['input']['parts'])

    def test_software_preview_identical_silhouettes(self):
        result = self.tool('render_preview', **self.inputs, output_mesh=str(self.hair))
        self.assertEqual(result['qa']['bbox_coverage'], [1.]*3)
        for m in result['qa']['silhouette_coverage'].values():
            self.assertEqual(m['iou'], 1.)
        standalone = self.tool('render_preview', **self.inputs)
        self.assertTrue(all(m['source_fraction'] > .05 for m in standalone['qa']['silhouette_coverage'].values()))

    def test_preview_rejects_case_alias_input(self):
        alias_input = self.root / 'preview_case_input.png'
        alias_input.write_bytes(b'placeholder')
        alias_output = self.root / 'PREVIEW_CASE_INPUT.PNG'
        if not alias_output.exists() or alias_input.stat().st_ino != alias_output.stat().st_ino:
            self.skipTest('Filesystem is case-sensitive')
        error = server.call_tool('anyhair_render_preview', dict(
            input_path=str(alias_input),
            output_path=str(alias_output),
        ))
        self.assertTrue(error['isError'])
        self.assertIn('Preview cannot replace an input', error['content'][0]['text'])
        self.assertEqual(alias_input.read_bytes(), b'placeholder')

    def test_numpy_strands_lengths_and_surface_distance(self):
        mesh = load_mesh(self.hair)
        roots = mesh.positions[mesh.indices[:2]].mean(axis=1)
        points = np.stack((roots, roots+[0, 0, .03]), axis=1).reshape(-1, 3)
        result = GroomResult({'offsets': np.array([0, 2, 4])}, {'positions_xyz': points}, {}, {}, {}, [], {}, 1., 101)
        qa, png = diagnose(mesh, result)
        self.assertAlmostEqual(qa['strand_length']['mean_m'], .03)
        self.assertAlmostEqual(qa['root_to_source']['max_m'], 0.)
        self.assertTrue(png.startswith(b'\x89PNG'))

    def test_depth_order_and_independent_masks(self):
        # In front the output is completely hidden; from the back it wins.
        points = np.array([[-1., 0, -1.], [1., 0, -1.], [0., 0, 1.]])
        mesh = MeshData(points, [[0, 1, 2]])
        behind = MeshData(points + [0, .5, 0], [[0, 1, 2]])
        qa, png = diagnose(mesh, behind)
        rows = np.frombuffer(zlib.decompress(png[41:-16]), np.uint8).reshape(800, 2401)
        rgb = rows[:, 1:].reshape(800, 800, 3)
        self.assertGreater(rgb[216, 200, 2], rgb[216, 200, 1])
        self.assertGreater(rgb[616, 600, 1], rgb[616, 600, 2])
        self.assertEqual(qa['silhouette_coverage']['FRONT']['coverage'], 1.)

    def test_solver_adapters_without_native_or_blender(self):
        # Replace just the ABI boundary. Real CLI validation, export and QA still run.
        mesh = load_mesh(self.cap)
        n = len(mesh.positions)
        ranges = np.zeros(1, dtype=[('first_vertex', 'u4'), ('first_index', 'u4')])
        cards = CardsResult(mesh.positions, np.tile([0, 0, 1.], (n, 1)), np.ones((n, 4)), mesh.indices,
                            ranges, {}, {'triangle_budget': 5000}, {}, [], {})
        scalp = dict(positions_xyz=mesh.positions, triangle_indices=mesh.indices, vertex_uv=np.zeros((n, 2)))
        groom = GroomResult({'offsets': np.array([0, 3])}, {'positions_xyz': mesh.positions[:3]},
                            scalp, {}, {}, [], {}, 1., 101)
        with (patch('anyhair.commands.find_native_library', return_value=self.root/'unused'),
              patch('anyhair.commands.solve_cards_mesh', return_value=cards) as solve_cards,
              patch('anyhair.commands.solve_groom_mesh', return_value=groom) as solve_groom):
            args = dict(self.inputs, render_preview=True, scalp=str(self.cap), scalp_flip_normals=True)
            result = self.tool('solve_cards', **args, style='realistic', atlas_size=512, budget=5000)
            self.assertEqual(result['qa']['card_count'], 1)
            self.assertEqual(solve_cards.call_args.args[1]['atlas_width'], 512)
            self.assertTrue(solve_cards.call_args.kwargs['scalp'].flip_normals)
            result = self.tool('solve_groom', **args, formats=['scalp-obj'], preset='TOUSLED', strand_count=350)
            self.assertEqual(result['qa']['curve_count'], 1)
            self.assertEqual(solve_groom.call_args.args[1]['hair_style_preset'], 'TOUSLED')
            with patch('anyhair.export_io.find_blender_executable', return_value=None):
                new_dir = self.root/'unpublished'
                error = server.call_tool('anyhair_solve_cards', dict(args, preview_backend='blender', out_dir=str(new_dir)))
                self.assertTrue(error['isError'])
                self.assertIn('blender_not_found', error['content'][0]['text'])
                self.assertFalse(new_dir.exists())

    @unittest.skipUnless(_has_live_native_dll(), 'Native solver unavailable')
    def test_groom_preview(self):
        result = self.tool('solve_groom', **self.inputs, preset='LIGHT', strand_count=750, scalp=str(self.cap),
                           formats=['ue-abc'], render_preview=True, params={'gn_children': 2})
        qa = result['qa']
        self.assertEqual(result['export_geometry_mode'], 'raw_control_polygon')
        self.assertIn('gn_children', result['unapplied_lookdev_fields'])
        self.assertGreater(qa['curve_count'], 0)
        self.assertGreater(qa['strand_length']['p95_m'], 0)
        self.assertGreater(qa['root_to_source']['count'], 0)
        self.assertGreater(qa['silhouette_coverage']['FRONT']['coverage'], .05)
        self.assertEqual(json.loads(Path(result['manifest_path']).read_text('utf8'))['qa'], qa)

    @unittest.skipUnless(_has_live_native_dll(), 'Native solver unavailable')
    def test_facial_without_png(self):
        from tests.test_facial_groom import open_annulus
        path = _write_minimal_glb(self.root/'beard.glb', *open_annulus())
        data = self.tool('solve_groom', input_path=str(path), out_dir=str(self.root/'beard'), up_axis='z',
                         target_mode='facial', facial_preset='SHORT_BEARD', front_axis='NEG_Y', strand_count=256)
        self.assertGreater(data['qa']['curve_count'], 0)
        self.assertNotIn('preview_path', data)
        self.assertEqual(data['results']['groom']['stats']['solver_mode'], 'facial')

    @unittest.skipUnless(_has_live_native_dll(), 'Native solver unavailable')
    def test_cards_preview(self):
        data = self.tool('solve_cards', **self.inputs, scalp=str(self.cap), style='anime', budget=5000,
                         atlas_size=256, formats=['glb'], render_preview=True)
        qa = data['qa']
        self.assertGreater(qa['card_count'], 0)
        self.assertTrue(0 < qa['triangle_count'] <= qa['triangle_budget'] == 5000)
        self.assertTrue(qa['within_budget'])
        self.assertEqual(qa['atlas_planes'][0]['width'], 256)
        self.assertTrue(all(Path(item['path']).is_file() for item in data['artifacts']))


class BridgeTests(unittest.TestCase):
    def test_offline_and_mock_roundtrip(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            result = server.call_tool('anyhair_blender_status', dict(port=sock.getsockname()[1]))['structuredContent']
            self.assertFalse(result['connected'])
            self.assertIn('Start MCP Bridge', result['instructions'])

        class Mock(socketserver.StreamRequestHandler):
            def handle(self):
                msg = json.loads(self.rfile.readline())
                self.wfile.write(lines(dict(jsonrpc='2.0', id=msg['id'], result={'echo': msg})))

        with socketserver.TCPServer(('127.0.0.1', 0), Mock) as tcp:
            port = tcp.server_address[1]
            worker = threading.Thread(target=tcp.serve_forever, args=(.02,), daemon=True)
            worker.start()
            try:
                status = server.call_tool('anyhair_blender_status', dict(port=port))['structuredContent']
                self.assertTrue(status['connected'])
                self.assertEqual(status['echo']['method'], 'get_status')
                args = dict(port=port, action='select_source', params={'name': 'Hair'})
                reply = server.call_tool('anyhair_blender_action', args)['structuredContent']
                self.assertEqual(reply['echo'], request('select_source', 1, name='Hair'))
            finally:
                tcp.shutdown()
                worker.join(1)

    def test_real_queue_timer_and_timeout_cancellation(self):
        from addon.any_hair import mcp_bridge as bridge
        seen = []

        def action(method, params):
            seen.append((method, threading.current_thread()))
            return {'pong': True}

        with patch.object(bridge, '_action', action), patch.dict(sys.modules, {'bpy': unittest.mock.MagicMock()}) as modules:
            timers = modules['bpy'].app.timers
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            with patch.dict('os.environ', ANYHAIR_BLENDER_BRIDGE_PORT=str(port)):
                bridge.start()
            try:
                timers.register.assert_called_once()
                tick = timers.register.call_args.args[0]
                results = []

                def ping():
                    results.append(server.call_tool('anyhair_blender_action', dict(port=port, action='ping')))

                thread = threading.Thread(target=ping)
                thread.start()
                until = time.monotonic()+3
                while thread.is_alive() and time.monotonic() < until:
                    tick()
                    thread.join(.01)
                self.assertTrue(results[0]['structuredContent']['pong'])
                self.assertEqual(seen, [('ping', threading.main_thread())])
                with patch.object(bridge, '_TIMEOUT', .03):
                    ping()  # No timer tick during the request.
                self.assertTrue(results[1]['isError'])
                self.assertIn('cancelled', results[1]['content'][0]['text'])
                tick()
                self.assertEqual(len(seen), 1)
            finally:
                bridge.stop()
            timers.unregister.assert_called_once_with(tick)
            self.assertIsNone(bridge.port())


if __name__ == '__main__':
    unittest.main()

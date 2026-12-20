"""Opt-in loopback bridge. Socket threads only exchange plain JSON and wait on events."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import socket
import socketserver
import threading
from typing import Any

Json = dict[str, Any]
_TIMEOUT = 120.0


def _main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Blender operations must run on the main thread')


def _path(params: Json, suffix: str) -> Path:
    path = Path(params['filepath']).expanduser()
    if not path.is_absolute() or path.suffix.lower() != suffix:
        raise ValueError(f'Provide an absolute {suffix} filepath')
    return path


def _capture(context, path: Path) -> Json:
    import bpy
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next(r for r in area.regions if r.type == 'WINDOW')
            with context.temp_override(window=window, area=area, region=region):
                render = context.scene.render
                old = render.filepath, render.image_settings.file_format, render.resolution_percentage
                try:
                    render.filepath = str(path)
                    render.image_settings.file_format = 'PNG'
                    render.resolution_percentage = max(1, min(100, 96000//max(render.resolution_x, render.resolution_y)))
                    _finished(bpy.ops.render.opengl(write_still=True, view_context=True))
                finally:
                    render.filepath, render.image_settings.file_format, render.resolution_percentage = old
            return {'preview_path': str(path)}
    raise RuntimeError('Open a 3D viewport to capture a live preview')


def _finished(status: set[str]) -> None:
    if 'FINISHED' not in status:
        raise RuntimeError(f'AnyHair operator did not finish: {sorted(status)}')


def _mesh(context, name: str):
    obj = context.view_layer.objects.get(name)
    if obj is None or obj.type != 'MESH':
        raise ValueError(f'No such mesh in the current view layer: {name}')
    return obj


def _action(method: str, params: Json) -> Json:
    _main_thread()
    import bpy
    from .core import presets

    context = bpy.context
    settings = context.scene.any_hair
    ops = bpy.ops.any_hair
    if method == 'ping':
        return {'pong': True}
    if method == 'get_status':
        return dict(blender=bpy.app.version_string, scene=context.scene.name,
                    source_mesh=settings.source_mesh.name if settings.source_mesh else None,
                    output_mode=settings.output_mode, groom_mode=settings.groom_mode)
    if method == 'list_objects':
        return {'objects': [dict(name=o.name, type=o.type, selected=o.select_get()) for o in context.view_layer.objects]}
    if method == 'select_source':
        source = _mesh(context, params['name'])
        if context.mode != 'OBJECT' or not source.visible_get():
            raise ValueError('Select a visible mesh in Object Mode')
        for obj in context.selected_objects:
            obj.select_set(False)
        source.select_set(True)
        context.view_layer.objects.active = settings.source_mesh = source
    elif method == 'set_params':
        # Only settings declared by the add-on; no arbitrary object paths or operators.
        values = {}
        for key, value in params.items():
            prop = settings.bl_rna.properties.get(key)
            if not prop or prop.is_readonly or key not in type(settings).__annotations__ or key == 'mcp_bridge_port':
                raise ValueError(f'Unknown or protected setting: {key}')
            if prop.type == 'POINTER':
                value = None if value is None else _mesh(context, value)
            elif prop.type == 'ENUM' and value not in prop.enum_items.keys():
                raise ValueError(f'Invalid {key}: {value}')
            values[key] = value
        for key, value in values.items():
            setattr(settings, key, value)
    elif method == 'apply_preset':
        name = params['preset'].upper().replace('-', '_')
        if name in presets.GROOM_PRESETS:
            _finished(ops.apply_preset(preset=name))
        elif name in presets.CARD_PRESETS:
            _finished(ops.apply_card_preset(preset=name))
        elif name in presets.HEAD_PRESETS:
            settings.groom_mode, settings.hair_style_preset = 'HEAD_HAIR', name
        elif name in presets.FACIAL_PRESETS:
            settings.groom_mode, settings.facial_preset = 'FACIAL_HAIR', name
        else:
            raise ValueError(f'Unknown preset: {name}')
    elif method in ('generate_groom', 'generate_cards'):
        cards = method == 'generate_cards'
        settings.output_mode = 'CARDS' if cards else 'CURVES'
        _finished(ops.generate_cards() if cards else ops.generate())
    elif method in ('export_ue', 'export_xgen'):
        path = _path(params, '.abc')
        operator = ops.export_alembic if method == 'export_ue' else ops.export_xgen
        _finished(operator(filepath=str(path)))
        return dict(filepath=str(path))
    elif method == 'capture_viewport_preview':
        return _capture(context, _path(params, '.png'))
    else:
        raise LookupError(f'Unknown action: {method}')
    return dict(ok=True, action=method)


@dataclass
class _Job:
    method: str
    params: Json
    done: threading.Event = field(default_factory=threading.Event)
    reply: Json = field(default_factory=dict)
    started: bool = False


def _error(code: int, message: str) -> Json:
    return dict(error=dict(code=code, message=message))


class _Handler(socketserver.StreamRequestHandler):
    timeout = 5

    def handle(self) -> None:
        try:
            while line := self.rfile.readline(1 << 20):
                if not line.endswith(b'\n'):
                    return
                request_id = None
                try:
                    request = json.loads(line.decode('utf8'))
                    if not isinstance(request, dict) or request.get('jsonrpc') != '2.0' or not isinstance(request.get('method'), str):
                        reply = _error(-32600, 'Invalid Request')
                    elif 'id' not in request:
                        continue
                    elif type(request['id']) not in (str, int):
                        reply = _error(-32600, 'Invalid request id')
                    else:
                        request_id = request['id']
                        params = request.get('params', {})
                        if not isinstance(params, dict):
                            reply = _error(-32602, 'Expected object params')
                        else:
                            reply = self.server.submit(_Job(request['method'], params))
                except (ValueError, RecursionError):
                    reply = _error(-32700, 'Parse error')
                frame = dict(jsonrpc='2.0', id=request_id, **reply)
                self.wfile.write((json.dumps(frame, allow_nan=False)+'\n').encode())
        except OSError:
            pass  # Idle timeout or disconnected peer.


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, port: int):
        super().__init__(('127.0.0.1', port), _Handler)
        self.jobs: queue.Queue[_Job] = queue.Queue(maxsize=32)
        self.lock = threading.Lock()
        self.stopped = False
        self.clients: set[socket.socket] = set()
        self.thread = threading.Thread(target=self.serve_forever, args=(.05,), daemon=True, name='AnyHair MCP')

    def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
        peer, address = super().get_request()
        with self.lock:
            self.clients.add(peer)
        return peer, address

    def shutdown_request(self, request: socket.socket) -> None:
        with self.lock:
            self.clients.discard(request)
        super().shutdown_request(request)

    def submit(self, job: _Job) -> Json:
        with self.lock:
            if self.stopped or self.jobs.full():
                return _error(-32000, 'Bridge stopped or busy')
            self.jobs.put_nowait(job)
        if not job.done.wait(_TIMEOUT):
            with self.lock:
                if not job.done.is_set():
                    job.done.set()  # A queued, timed-out edit must never run later.
                    state = 'already running; inspect the scene before retrying' if job.started else 'cancelled'
                    return _error(-32001, f'Main-thread timeout ({state})')
        return job.reply

    def tick(self) -> float | None:
        _main_thread()
        with self.lock:
            if self.stopped:
                return None
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                return .05
            if job.done.is_set():
                return .01
            job.started = True
        try:
            reply = dict(result=_action(job.method, job.params))
        except Exception as exc:
            reply = _error(-32601 if type(exc) is LookupError else -32000, str(exc))
        with self.lock:
            job.reply = reply
            job.done.set()
        return .01

    def close(self) -> None:
        with self.lock:
            self.stopped = True
            while not self.jobs.empty():
                job = self.jobs.get_nowait()
                job.reply = _error(-32000, 'Bridge stopped')
                job.done.set()
        if self.thread.is_alive():
            self.shutdown()
            self.thread.join(timeout=1)
        # Wake idle readers too, not just jobs waiting for the main thread.
        with self.lock:
            for client in self.clients:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.server_close()


_server: _Server | None = None


def port() -> int | None:
    return _server.server_address[1] if _server else None


def _pump() -> float | None:
    return _server.tick() if _server else None


def start(default_port: int = 9876) -> None:
    global _server
    _main_thread()
    import bpy
    if _server:
        return
    number = int(os.environ.get('ANYHAIR_BLENDER_BRIDGE_PORT', default_port))
    if not 1 <= number <= 65535:
        raise ValueError('Invalid AnyHair bridge port')
    _server = _Server(number)
    try:
        bpy.app.timers.register(_pump, first_interval=.05, persistent=True)
        _server.thread.start()
    except Exception:
        stop()
        raise


def stop() -> None:
    global _server
    _main_thread()
    if _server:
        import bpy
        if bpy.app.timers.is_registered(_pump):
            bpy.app.timers.unregister(_pump)
        _server.close()
        _server = None

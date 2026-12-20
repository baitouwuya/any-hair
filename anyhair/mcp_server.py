"""Synchronous MCP stdio endpoint. Only the transport writes to the protocol stream."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
import sys
from typing import Any, BinaryIO, NoReturn

from . import __version__, commands, mcp_tools
from .export_io import json_bytes
from .model import CliError

VERSIONS = ('2025-06-18', '2025-03-26', '2024-11-05')
_RESOURCES = {'anyhair://doctor': ('Environment and native ABI', commands.cmd_doctor),
              'anyhair://presets': ('AnyHair presets and lookdev scope', commands.cmd_presets),
              **{f'anyhair://schema/{name}': (f'{name.title()} schema', lambda n=name: commands.get_schema(n))
                 for name in ('groom', 'cards')}}
Json = dict[str, Any]


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _error(request_id: str | int | None, code: int, message: str) -> Json:
    return dict(jsonrpc='2.0', id=request_id, error=dict(code=code, message=message))


def _text(value: Json) -> str:
    return json_bytes(value).decode('utf8').rstrip('\n')


def call_tool(name: str, arguments: Json, version: str = VERSIONS[0]) -> Json:
    with redirect_stdout(sys.stderr):
        try:
            mcp_tools.validate(name, arguments)
        except ValueError as exc:
            raise RpcError(-32602, str(exc)) from exc
        try:
            data = mcp_tools.execute(name, arguments)
            content = [dict(type='text', text=_text(data))]
            if name in ('anyhair_solve_groom', 'anyhair_solve_cards', 'anyhair_render_preview') and 'preview_path' in data:
                content.append(mcp_tools.image(data['preview_path']))
            result = dict(content=content, isError=False)
            if version == VERSIONS[0]:
                result['structuredContent'] = data
            return result
        except Exception as exc:
            error = exc.to_dict() if isinstance(exc, CliError) else dict(message=str(exc) or type(exc).__name__)
            return dict(content=[dict(type='text', text=_text(dict(error=error)))], isError=True)


class Session:
    def __init__(self) -> None:
        self.version: str | None = None
        self.ready = False

    def _request(self, method: str, params: Json) -> Json:
        if method == 'ping':
            return {}
        if method == 'initialize':
            if self.version is not None:
                raise RpcError(-32600, 'Already initialized')
            version = params.get('protocolVersion')
            if not isinstance(version, str) or not all(isinstance(params.get(k, {}), dict)
                                                        for k in ('capabilities', 'clientInfo')):
                raise RpcError(-32602, 'Invalid initialize parameters')
            self.version = version if version in VERSIONS else VERSIONS[0]
            return dict(protocolVersion=self.version, serverInfo=dict(name='anyhair', version=__version__),
                        capabilities=dict(tools={'listChanged': False}, resources={'subscribe': False, 'listChanged': False}))
        if not self.ready or self.version is None:
            raise RpcError(-32002, 'Server not initialized')
        if method == 'tools/list':
            return dict(tools=[dict(name=name, **tool) for name, tool in mcp_tools.TOOLS.items()])
        if method == 'tools/call':
            name, args = params.get('name'), params.get('arguments', {})
            if not isinstance(name, str) or not isinstance(args, dict):
                raise RpcError(-32602, 'Expected tool name and object arguments')
            return call_tool(name, args, self.version)
        if method == 'resources/list':
            return dict(resources=[dict(uri=uri, name=entry[0], mimeType='application/json')
                                   for uri, entry in _RESOURCES.items()])
        if method == 'resources/read':
            uri = params.get('uri')
            if not isinstance(uri, str):
                raise RpcError(-32602, 'Expected a resource URI')
            if uri not in _RESOURCES:
                raise RpcError(-32002, f'Resource not found: {uri}')
            return dict(contents=[dict(uri=uri, mimeType='application/json', text=_text(_RESOURCES[uri][1]()))])
        raise RpcError(-32601, f'Method not found: {method}')

    def dispatch(self, message: Any) -> Json | list[Json] | None:
        # Only the March revision requires receiving JSON-RPC batches.
        if isinstance(message, list) and message and self.version == '2025-03-26':
            replies = [self._single(item) for item in message]
            return [reply for reply in replies if reply is not None] or None
        return self._single(message)

    def _single(self, message: Any) -> Json | None:
        if not isinstance(message, dict) or message.get('jsonrpc') != '2.0':
            return _error(None, -32600, 'Invalid Request')
        method, request_id = message.get('method'), message.get('id')
        if 'method' not in message and 'id' in message and ('result' in message or 'error' in message):
            return None  # Never respond to a response.
        if not isinstance(method, str) or ('id' in message and type(request_id) not in (str, int)):
            return _error(None, -32600, 'Invalid Request')
        params = message.get('params', {})
        if 'id' not in message:
            if method == 'notifications/initialized' and self.version and isinstance(params, dict):
                self.ready = True
            return None
        try:
            if not isinstance(params, dict):
                raise RpcError(-32602, 'Expected object params')
            with redirect_stdout(sys.stderr):
                result = self._request(method, params)
            return dict(jsonrpc='2.0', id=request_id, result=result)
        except RpcError as exc:
            return _error(request_id, exc.code, str(exc))
        except Exception as exc:
            print(f'AnyHair: {exc}', file=sys.stderr)
            return _error(request_id, -32603, 'Internal error')


def _invalid_number(token: str) -> NoReturn:
    raise ValueError(f'Invalid number: {token}')


def _read(stream: BinaryIO, line: bytes) -> Any:
    if line.lower().startswith(b'content-length:'):
        size = int(line.partition(b':')[2])
        if not 0 < size <= 16 << 20:
            raise ValueError('Invalid Content-Length')
        while (header := stream.readline()).strip():
            if b':' not in header:
                raise ValueError('Invalid framing header')
        line = stream.read(size)
        if len(line) != size:
            raise ValueError('Truncated message')
    return json.loads(line.decode('utf8'), parse_constant=_invalid_number)


def serve(stream: BinaryIO, output: BinaryIO) -> None:
    session = Session()
    while line := stream.readline():
        if not line.strip():
            continue
        try:
            reply = session.dispatch(_read(stream, line))
        except (ValueError, RecursionError):
            reply = _error(None, -32700, 'Parse error')
        if reply is not None:
            output.write(json_bytes(reply))
            output.flush()


def main() -> int:
    output = sys.stdout.buffer
    try:
        with redirect_stdout(sys.stderr):
            serve(sys.stdin.buffer, output)
    except BrokenPipeError:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

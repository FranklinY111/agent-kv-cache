"""Local HTTP tool bridge for harnesses written in any language."""

from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Lock
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from harness_runner import ROOT, Episode, dump, json_value
from trace_pilot.simulator.city import City
from trace_pilot.simulator.profiles import functions


class Bridge(ThreadingHTTPServer):
    def __init__(self, address):
        self.city = City.load()
        self.sessions = {}
        self.lock = Lock()
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def json_response(self, payload, status=200):
        raw = dump(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def body(self):
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 4 * 1024 * 1024:
            raise ValueError('Expected JSON body of at most 4 MiB')
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError('Expected JSON object')
        return value

    def dispatch(self):
        try:
            path = urlsplit(self.path).path.strip('/').split('/')
            if path == ['health'] and self.command == 'GET':
                return self.json_response({'status': 'ready', 'profile': 'beijing'})
            if path == ['v1', 'tools'] and self.command == 'GET':
                return self.json_response(functions('beijing'))
            if path[:2] == ['v1', 'skills'] and self.command == 'GET':
                index = json.loads((ROOT / 'skills_index.json').read_text(encoding='utf-8'))
                if len(path) == 2:
                    return self.json_response(index)
                if len(path) == 3:
                    name = unquote(path[2])
                    skill = next((skill for skill in index['skills'] if skill['name'] == name), None)
                    if skill:
                        return self.json_response({'name': name, 'content': (ROOT / skill['path']).read_text(encoding='utf-8')})
            if path == ['v1', 'sessions'] and self.command == 'POST':
                body = self.body()
                case = {'case_id': body.get('case_id', 'external'), 'profile': body.get('profile', 'beijing'),
                        'context_init_config': body['context_init_config']}
                session_id = uuid4().hex
                episode = Episode(self.server.city, case)
                with self.server.lock:
                    self.server.sessions[session_id] = (episode, Lock())
                return self.json_response({'session_id': session_id, 'public_context': episode.public_context()}, 201)
            if len(path) >= 3 and path[:2] == ['v1', 'sessions']:
                with self.server.lock:
                    session = self.server.sessions.get(path[2])
                if session is None:
                    return self.json_response({'error': 'unknown_session'}, 404)
                episode, session_lock = session
                with session_lock:
                    if len(path) == 3 and self.command == 'DELETE':
                        with self.server.lock:
                            self.server.sessions.pop(path[2], None)
                        return self.json_response({'removed': True})
                    if path[3:] == ['context'] and self.command == 'GET':
                        return self.json_response(episode.public_context())
                    if path[3:] == ['state'] and self.command == 'GET':
                        return self.json_response({'state': json_value(episode.world.snapshot()), 'tool_trace': episode.steps})
                    if path[3:] == ['tools'] and self.command == 'POST':
                        call = self.body()
                        step = episode.execute(call, f'call_{len(episode.steps)}')
                        return self.json_response({'receipt': step['receipt'], 'tool_call_id': step['tool_call_id'],
                                                   'ok': step['ok'], 'tool_latency_ms': step['tool_latency_ms']})
            self.json_response({'error': 'unknown_endpoint'}, 404)
        except (KeyError, ValueError, TypeError) as error:
            self.json_response({'error': 'invalid_request', 'message': str(error)}, 400)

    do_GET = dispatch
    do_POST = dispatch
    do_DELETE = dispatch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18769)
    args = parser.parse_args()
    server = Bridge(('127.0.0.1', args.port))
    print(f'Beijing simulator bridge http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

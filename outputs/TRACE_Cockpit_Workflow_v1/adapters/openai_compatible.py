"""Example adapter for an OpenAI-compatible local or remote model server."""

import json
import os
from urllib.request import Request, build_opener, ProxyHandler


def respond(messages, tools, context):
    base = os.environ.get('HARNESS_BASE_URL', 'http://127.0.0.1:18088/v1').rstrip('/')
    model = os.environ.get('HARNESS_MODEL', 'local-model')
    request_messages = [dict(message) for message in messages]
    request_messages[0]['content'] += '\n\n' + context['policy']
    configured = os.environ.get('HARNESS_TRACE_SKILLS', '').strip()
    if configured:
        from pathlib import Path
        names = [name.strip() for name in configured.split(',') if name.strip()]
        available = {item['name'] for item in context['skill_index']['skills']}
        if set(names) - available:
            raise ValueError('Unknown TRACE skill selected in HARNESS_TRACE_SKILLS')
        texts = [(Path(context['skill_bank_dir']) / name / 'SKILL.md').read_text(encoding='utf-8') for name in names]
        request_messages[0]['content'] += '\n\n' + '\n\n'.join(texts)
    else:
        names = []
    request = {'model': model, 'messages': request_messages, 'tools': tools,
               'tool_choice': 'auto', 'temperature': float(os.environ.get('HARNESS_TEMPERATURE', '0')),
               'max_tokens': int(os.environ.get('HARNESS_MAX_TOKENS', '1024'))}
    headers = {'Content-Type': 'application/json'}
    key = os.environ.get('HARNESS_API_KEY')
    if key:
        headers['Authorization'] = 'Bearer ' + key
    conn = build_opener(ProxyHandler({}))
    http_request = Request(base + '/chat/completions', data=json.dumps(request, ensure_ascii=False).encode('utf-8'), headers=headers)
    with conn.open(http_request, timeout=float(os.environ.get('HARNESS_TIMEOUT', '120'))) as response:
        result = json.load(response)
    message = result['choices'][0]['message']
    return {'content': message.get('content'), 'tool_calls': message.get('tool_calls', []),
            'metrics': {'usage': result.get('usage', {}), 'timings': result.get('timings', {})},
            'selected_skills': names}

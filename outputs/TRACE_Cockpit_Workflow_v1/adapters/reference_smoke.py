"""Integration smoke adapter. Deliberately reads reference actions; never a model baseline."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'dataset' / 'supervision_1000.jsonl'
REFERENCE = {}


def respond(messages, tools, context):
    if not REFERENCE:
        with DATA.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                REFERENCE[item['task_id']] = item
    case_id = context['case_id'].rsplit('-V', 1)[0]
    turn = REFERENCE[case_id]['turns'][context['turn_index']]
    since_user = 0
    for message in reversed(messages):
        if message['role'] == 'user':
            break
        if message['role'] == 'tool':
            since_user += 1
    if since_user == len(turn['calls']):
        return {'content': turn['reference_reply'], 'tool_calls': [], 'selected_skills': turn['skills']}
    action = turn['calls'][since_user]
    return {'content': None, 'tool_calls': [{'type': 'function', 'function': {
        'name': action['name'], 'arguments': action['kwargs']}}], 'selected_skills': [action['skill']]}

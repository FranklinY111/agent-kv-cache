"""Run a model or agent harness against the fixed Beijing user conversations."""

import argparse
import asyncio
from copy import deepcopy
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import time

from trace_pilot.simulator.catalog import TOOL_CATALOG, ToolError
from trace_pilot.simulator.city import City
from trace_pilot.simulator.profiles import create_world, functions, parse_call
from trace_pilot.simulator.replay import matches


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'


def json_value(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_adapter(specification):
    module_name, separator, attribute = specification.rpartition(':')
    if not separator or not attribute:
        raise ValueError('Adapter must be module:callable or path.py:callable')
    if module_name.endswith('.py'):
        path = Path(module_name).resolve()
        spec = importlib.util.spec_from_file_location('external_harness_adapter', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    callback = getattr(module, attribute)
    if not callable(callback):
        raise TypeError(f'Adapter {specification} is not callable')
    return callback


class Episode:
    """Own one independent simulator world throughout a multi-turn dialogue."""

    def __init__(self, city, case):
        if case['profile'] != 'beijing':
            raise ValueError('The portable simulator supports the Beijing profile')
        self.case = case
        self.world = create_world(city, case['profile'], case['context_init_config'])
        self.tools = functions(case['profile'])
        self.skill_index = json.loads((ROOT / 'skills_index.json').read_text(encoding='utf-8'))
        self.policy = (ROOT / 'provenance' / 'car_bench_policy.md').read_text(encoding='utf-8')
        self.initial_state = json_value(self.world.snapshot())
        self.steps = []

    def public_context(self):
        state = self.world.snapshot()
        return {'location_id': state['location'], 'location_name': state['location_name'], 'clock': state['clock']}

    def adapter_context(self, turn_index, model_step):
        public = self.public_context()
        policy = self.policy.replace('{{placeholder_location_based_on_task_context_init_config}}', public['location_name'])
        policy = policy.replace('{{placeholder_datetime_based_on_task_context_init_config}}', public['clock'])
        return {
            'case_id': self.case['case_id'],
            'profile': self.case['profile'],
            'turn_index': turn_index,
            'model_step': model_step,
            'new_case': turn_index == 0 and model_step == 0,
            'public_context': public,
            'skill_bank_dir': str(ROOT / 'provenance' / 'trace_skills' / 'upstream'),
            'skill_index': self.skill_index,
            'policy': policy,
        }

    def execute(self, call, call_id):
        start = time.perf_counter()
        name = None
        arguments = None
        try:
            name, arguments = parse_call(call, self.case['profile'])
            receipt = self.world.call(name, arguments)
        except (ToolError, ValueError, TypeError, KeyError) as error:
            receipt = {'ok': False, 'tool': name, 'error': getattr(error, 'code', 'invalid_arguments'), 'message': str(error)}
        elapsed = (time.perf_counter() - start) * 1000
        if receipt['ok']:
            result = {'status': 'SUCCESS', 'result': receipt['result']}
        else:
            result = {'status': 'ERROR', 'error': receipt.get('error'), 'message': receipt.get('message')}
        step = {'index': len(self.steps), 'tool_call_id': call_id, 'name': name,
                'arguments': arguments, 'ok': receipt['ok'], 'receipt': json_value(result),
                'tool_latency_ms': elapsed}
        if name in TOOL_CATALOG and TOOL_CATALOG[name]['kind'] == 'write':
            step['state_after'] = json_value(self.world.snapshot())
        self.steps.append(step)
        return step


def normalized_tool_call(raw, index):
    function = raw.get('function', raw)
    name = function.get('name', raw.get('tool', ''))
    arguments = function.get('arguments', raw.get('arguments', raw.get('kwargs', {})))
    if not isinstance(arguments, str):
        arguments = dump(arguments)
    call_id = raw.get('id')
    if not isinstance(call_id, str) or not call_id:
        call_id = f'call_{index}'
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def invoke_adapter(callback, messages, episode, turn_index, model_step):
    start = time.perf_counter()
    response = callback(deepcopy(messages), deepcopy(episode.tools), episode.adapter_context(turn_index, model_step))
    if inspect.isawaitable(response):
        response = asyncio.run(response)
    latency = (time.perf_counter() - start) * 1000
    if not isinstance(response, dict):
        raise TypeError('Harness response must be an object')
    content = response.get('content')
    if content is not None and not isinstance(content, str):
        raise TypeError('Harness content must be a string or null')
    calls = response.get('tool_calls') or []
    if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
        raise TypeError('Harness tool_calls must be an array of objects')
    return response, calls, latency


def reference_checks(record, reference):
    actual = record['turns']
    target = reference['turns']
    same_turn_count = len(actual) == len(target)
    turn_checks = []
    for observed, expected in zip(actual, target):
        actual_calls = [(step['name'], step['arguments']) for step in observed['steps']]
        expected_calls = [(step['name'], step['kwargs']) for step in expected['calls']]
        turn_checks.append({
            'exact_tool_sequence': actual_calls == expected_calls,
            'goal_state_match': matches(observed['state_after'], expected['goal_state'], partial=True),
            'reference_state_match': matches(observed['state_after'], expected['expected_state'], partial=True),
            'all_tools_succeeded': all(step['ok'] for step in observed['steps']),
        })
    final_match = matches(record['final_state'], reference['expected_final_state'], partial=True)
    return {
        'complete': same_turn_count and record['completed'],
        'final_state_match': final_match,
        'all_turn_goal_states_match': same_turn_count and all(check['goal_state_match'] for check in turn_checks),
        'all_turn_reference_states_match': same_turn_count and all(check['reference_state_match'] for check in turn_checks),
        'exact_tool_sequence': same_turn_count and all(check['exact_tool_sequence'] for check in turn_checks),
        'all_tools_succeeded': all(step['ok'] for step in record['tool_trace']),
        'turns': turn_checks,
    }


def run_case(city, case, callback, reference, max_model_steps, max_tool_calls):
    episode = Episode(city, case)
    public = episode.public_context()
    messages = [{'role': 'system', 'content': (
        '你是车载助手。请根据中文用户的请求使用现有工具完成座舱任务，并基于工具真实回执回复。'
        f' 当前地点 {public["location_name"]}，当前时间 {public["clock"]}。'
    )}]
    turns = []
    failure = None
    for turn_index, user in enumerate(case['user_turns']):
        messages.append({'role': 'user', 'content': user})
        turn = {'turn_index': turn_index, 'user': user, 'steps': [], 'model_requests': [], 'assistant': None}
        try:
            for model_step in range(max_model_steps):
                response, calls, latency = invoke_adapter(callback, messages, episode, turn_index, model_step)
                model_record = {'model_step': model_step, 'latency_ms': latency,
                                'selected_skills': response.get('selected_skills', []),
                                'metrics': response.get('metrics', {})}
                if 'plan' in response:
                    model_record['plan'] = response['plan']
                turn['model_requests'].append(model_record)
                if not calls:
                    content = response.get('content')
                    if not content or not content.strip():
                        raise RuntimeError('Harness ended a turn without an answer')
                    messages.append({'role': 'assistant', 'content': content})
                    turn['assistant'] = content
                    break
                if len(turn['steps']) + len(calls) > max_tool_calls:
                    raise RuntimeError('Tool call limit reached for the current user turn')
                normalized = [normalized_tool_call(call, len(episode.steps) + offset) for offset, call in enumerate(calls)]
                seen_ids = {step['tool_call_id'] for step in episode.steps}
                for offset, call in enumerate(normalized):
                    if call['id'] in seen_ids:
                        call['id'] = f'call_{len(episode.steps)+offset}'
                        while call['id'] in seen_ids:
                            call['id'] += '_'
                    seen_ids.add(call['id'])
                messages.append({'role': 'assistant', 'content': response.get('content'), 'tool_calls': normalized})
                for call, original in zip(normalized, calls):
                    step = episode.execute(call, call['id'])
                    for annotation in ('skill', 'dependent_on_action_index'):
                        if annotation in original:
                            step[annotation] = original[annotation]
                    turn['steps'].append(step)
                    messages.append({'role': 'tool', 'tool_call_id': call['id'], 'name': call['function']['name'],
                                     'content': dump(step['receipt'])})
            else:
                raise RuntimeError('Model step limit reached for the current user turn')
        except Exception as error:
            turn['error'] = f'{type(error).__name__}: {error}'
            failure = turn['error']
        turn['state_after'] = json_value(episode.world.snapshot())
        turns.append(turn)
        if failure:
            break
    record = {
        'case_id': case['case_id'], 'supervision_id': case['supervision_id'], 'variant_id': case['variant_id'],
        'profile': case['profile'], 'completed': failure is None and len(turns) == len(case['user_turns']),
        'initial_state': episode.initial_state, 'turns': turns, 'tool_trace': episode.steps,
        'messages': messages, 'final_state': json_value(episode.world.snapshot()),
    }
    if failure:
        record['error'] = failure
    if reference is not None:
        record['reference_checks'] = reference_checks(record, reference)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, help='module:callable or path.py:callable')
    parser.add_argument('--cases', type=Path, default=DATA / 'harness_cases.jsonl')
    parser.add_argument('--reference', type=Path, default=DATA / 'supervision_1000.jsonl')
    parser.add_argument('--no-reference', action='store_true', help='Skip state and exact call sequence checks')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-id')
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-model-steps', type=int, default=32)
    parser.add_argument('--max-tool-calls', type=int, default=64)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1) or args.max_model_steps < 1 or args.max_tool_calls < 1:
        parser.error('Offsets and limits must be positive or zero as applicable')
    cases = list(read_jsonl(args.cases))
    if args.case_id:
        cases = [case for case in cases if case['case_id'] == args.case_id]
    cases = cases[args.offset:]
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        parser.error('No test cases matched the requested selection')
    references = {} if args.no_reference else {row['task_id']: row for row in read_jsonl(args.reference)}
    previous = set()
    if args.output.exists():
        if not args.resume:
            parser.error('Output already exists. Use --resume or a different output path.')
        previous = {row['case_id'] for row in read_jsonl(args.output)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    city = City.load()
    callback = load_adapter(args.adapter)
    completed = 0
    passed = 0
    with args.output.open('a', encoding='utf-8', newline='\n') as stream:
        for case in cases:
            if case['case_id'] in previous:
                continue
            reference = None if args.no_reference else references[case['supervision_id']]
            record = run_case(city, case, callback, reference, args.max_model_steps, args.max_tool_calls)
            stream.write(dump(record) + '\n')
            stream.flush()
            completed += int(record['completed'])
            passed += int(record.get('reference_checks', {}).get('all_turn_reference_states_match', False))
            print(f"{case['case_id']} {'completed' if record['completed'] else 'failed'} {len(record['tool_trace'])} calls", flush=True)
    print(f'Generated {len(cases)-len(previous & {case["case_id"] for case in cases})} traces; completed {completed}; all reference states matched {passed}', flush=True)


if __name__ == '__main__':
    main()

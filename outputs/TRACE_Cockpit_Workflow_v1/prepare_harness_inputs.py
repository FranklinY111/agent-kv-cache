"""Export model inputs without reference actions, skills labels or answers."""

import argparse
import json
from pathlib import Path

from trace_pilot.simulator.city import City
from trace_pilot.simulator.profiles import functions


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def read_records(path):
    # The workflow writes one JSON array item per line for large dataset streaming.
    with path.open(encoding='utf-8') as stream:
        assert stream.readline().strip() == '['
        for line in stream:
            text = line.strip()
            if text == ']':
                return
            if text:
                yield json.loads(text.removesuffix(','))
    raise ValueError('JSON array is incomplete')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=DATA / 'dialogues_codex_5000.json')
    parser.add_argument('--output', type=Path, default=DATA / 'harness_cases.jsonl')
    args = parser.parse_args()
    city = City.load()
    seen = set()
    with args.output.open('w', encoding='utf-8', newline='\n') as stream:
        for row in read_records(args.dataset):
            case_id = row['task_id']
            if case_id in seen:
                raise ValueError(f'Duplicate case ID: {case_id}')
            seen.add(case_id)
            item = {
                'case_id': case_id,
                'supervision_id': row['supervision_id'],
                'variant_id': row['variant_id'],
                'profile': row['profile'],
                'context_init_config': row['context_init_config'],
                'public_context': {
                    'location_id': row['context_init_config']['location'],
                    'location_name': city.names[row['context_init_config']['location']],
                    'clock': row['context_init_config']['clock'],
                },
                'user_turns': [turn['input'] for turn in row['turns']],
            }
            stream.write(dump(item) + '\n')
    tools = functions('beijing')
    (ROOT / 'tools.json').write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding='utf-8')
    source = ROOT / 'provenance' / 'trace_skills' / 'source.json'
    manifest = json.loads(source.read_text(encoding='utf-8'))
    index = {'revision': manifest['revision'], 'skills': [
        {'name': entry['name'], 'path': 'provenance/trace_skills/' + entry['path'], 'sha256': entry['sha256']}
        for entry in manifest['skills']]}
    (ROOT / 'skills_index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Exported {len(seen)} harness inputs, {len(tools)} tool schemas, {len(index["skills"])} TRACE skills')


if __name__ == '__main__':
    main()

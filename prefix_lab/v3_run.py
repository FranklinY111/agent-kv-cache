"""Single-model cockpit experiment, local Beijing simulator only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
from native import server
from context_run import City, Episode, normalized_tool_call
from data import write, OUT


def console_text(line):
    # A Windows PowerShell UTF-8 pipeline can begin with a byte order mark.
    return line.removeprefix('\ufeff').strip()


def smoke():
    episode = Episode(City.load(), dict(profile='beijing', context_init_config={}))
    call = normalized_tool_call(dict(name='get_climate_settings', kwargs={}), 0)
    step = episode.execute(call, 'call_0')
    assert step['ok'] and 'fan_level' in step['receipt']['result']
    write(OUT / 'v3_smoke.json', step['receipt'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT/'v3')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--interactive', action='store_true')
    parser.add_argument('--selective', action='store_true', help='In interactive mode only call Memory LLM on explicit preference updates')
    mode.add_argument('--only', choices=['trace','catalog','dialogues'])
    args = parser.parse_args()
    if args.selective and not args.interactive:
        parser.error('--selective requires --interactive')
    if args.smoke:
        return smoke()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    from v3_agents import Session, Mode
    from v3_cases import experiment
    with server(dest, slots=6, metrics=True) as api, ThreadPoolExecutor(max_workers=4) as pool:
        city = City.load()
        if args.interactive:
            session = Session(api, pool, city, Mode(selective=args.selective), api.template('SYSTEM_BLOCK','USER_BLOCK'))
            print('北京仿真。输入 /quit 退出。示例：记住我的风量偏好为3档')
            while True:
                try:
                    user = console_text(input('> '))
                except EOFError:
                    return
                if user.strip() == '/quit':
                    return
                try:
                    row = session.run(user)
                except ValueError as err:
                    print(err)
                    continue
                print(row['reply'], row['status'], row['state'])
                print([(r['role'],r['cache_n'],r['prompt_n']) for r in row['requests']])
        if args.pilot:
            return experiment(api, pool, city, dest, True)
        if args.only in (None, 'trace'):
            import v3_trace
            v3_trace.run(api, dest)
        if args.only in (None, 'catalog'):
            import v3_catalog
            v3_catalog.run(api, dest)
        if args.only in (None, 'dialogues'):
            experiment(api, pool, city, dest)
    if args.only is None:
        import v3_policy
        v3_policy.evaluate(dest)


if __name__ == '__main__':
    main()

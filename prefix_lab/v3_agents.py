"""Bounded, executable dialogue protocol for the Beijing simulator.
The router and the memory extractor observe the same utterance. Experts do not
see one another's histories. No write runs in a model worker thread.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
import re

from context_run import Episode, normalized_tool_call
from data import HEAD, LINKS, TOOLS, dump
from ordering import TOKENIZER
from retrieve import D

FAN, LIGHT = '温控', '照明'
ROUTER, MEMORY, CHAT = '路由', '记忆', '聊天'
ROLES = (FAN, LIGHT)
SLOT = {role: i for i, role in enumerate((ROUTER, MEMORY, FAN, LIGHT, CHAT))}
COLORS = dict(zip('红绿蓝黄白粉橙紫青', 'RED GREEN BLUE YELLOW WHITE PINK ORANGE PURPLE CYAN'.split()))
VALUES = {FAN: list('012345'), LIGHT: list(COLORS)}
SKILL = {FAN: 'climate-fan-speed', LIGHT: 'ambient-light-color'}
TOOL = {FAN: 'set_fan_speed', LIGHT: 'set_ambient_lights'}
LABEL = {FAN: '风量', LIGHT: '氛围灯'}
BOTH = '双域'
ROUTES = {FAN: (FAN,), LIGHT: (LIGHT,), BOTH: ROLES}
SYSTEM = {
    ROUTER: ('你是任务分派器。只输出一个标签。记住、修改偏好、忘记等信息管理选“记忆”，不调车。'
             '取消、不要操作选“停止”。闲聊问答选“聊天”。实际调车按下列规则：只调风量选“温控”，'
             '只改氛围灯选“照明”，同时调风量和氛围灯选“双域”。按偏好设置也算实际调车。'),
    MEMORY: ('你是记忆管理员。只提取用户明确要求记住、更新或忘记的个人偏好，不执行任何动作。'
             '记住风量3档输出风量3，记住氛围灯红色输出灯色红，删除选忘记风量或忘记灯色。'
             '临时调车、使用偏好、闲聊都输出无。'),
    CHAT: '你是无工具的中文聊天助手。聊日常话题，不能操作车辆或声称操作成功。只答一句，限20字。',
}
SYSTEM[ROUTER] += """
分类示例
记住我的氛围灯偏好为黄色 → 记忆
记住我的风量偏好为5档 → 记忆
更新我的风量偏好为4档 → 记忆
删除我的氛围灯偏好 → 记忆
不要操作氛围灯 → 停止
讲个笑话 → 聊天
把风量调到5档 → 温控
风量设为我的偏好档位 → 温控
把氛围灯设为偏好颜色 → 照明
氛围灯调成红色 → 照明
氛围灯改成橙色，风量调到2档 → 双域
风量调到5档，氛围灯改成绿色 → 双域
把风量设为偏好档位，氛围灯设为偏好颜色 → 双域
风量设为上次档位，氛围灯设为上次颜色 → 双域
请仿照示例分类，直接输出箭头右边的一个标签。"""
SYSTEM[MEMORY] += """
提取示例
记住我的风量偏好为5档 → 风量5
记住我的氛围灯偏好为黄色 → 灯色黄
记住我的氛围灯偏好为绿色 → 灯色绿
更新我的风量偏好为2档 → 风量2
更新我的氛围灯偏好为紫色 → 灯色紫
忘记我的风量偏好 → 忘记风量
删除我的氛围灯偏好 → 忘记灯色
风量调到2档，氛围灯调成绿色 → 无
风量设为偏好档位 → 无
请仿照示例提取，只输出箭头右边的内容。"""
OPTIONS = {ROUTER: [MEMORY, '停止', CHAT, FAN, LIGHT, BOTH],
           MEMORY: ['无', '忘记风量', '忘记灯色'] + ['风量'+v for v in VALUES[FAN]] + ['灯色'+v for v in VALUES[LIGHT]]}
for r in ROLES:
    OPTIONS[r] = VALUES[r] + ['缺失']
    SYSTEM[r] = ('你是座舱'+r+'助手。只选'+LABEL[r]+'的值。'
                 '明确值直接抄写，指令说按偏好则只读取偏好，说上次则只读取上次。无依据选缺失。'
                 '只输出一个选项：'+'、'.join(OPTIONS[r])+'。')


@lru_cache(None)
def catalog(role):
    skills = sorted(s for s in HEAD if D[s] == role)
    tools = sorted({t for s in skills for t in LINKS[s]})
    return '\n'.join(HEAD[s] for s in skills) + '\n' + dump([TOOLS[t] for t in tools]) + '\n'


@dataclass(frozen=True)
class Mode:
    layout: str = 'demand'
    parallel: bool = True
    cache: bool = True
    selective: bool = False


MODES = {'early': Mode('early'), 'late': Mode('late'), 'scoped': Mode('scoped'),
         'demand': Mode(), 'serial': Mode(parallel=False), 'off': Mode(cache=False),
         'no_read': Mode('no_read')}


def preference(user):
    """Only explicit commands are admissible evidence. No inferred consent."""
    for role, key in [(FAN, '风量'), (LIGHT, '灯色')]:
        label = LABEL[role]
        if re.fullmatch(r'(?:忘记|删除)(?:我的)?'+label+'偏好', user):
            return role, None, '忘记'+key
        match = re.fullmatch(r'(?:记住|更新)(?:我的)?'+label+r'偏好(?:为|是|改成)?(['+
                             ''.join(VALUES[role])+'])'+('档' if role == FAN else '色'), user)
        if match:
            return role, match[1], key+match[1]
    return None


def parse_command(user):
    """Allow only the defined imperative syntax. Unknown/conditional input abstains."""
    jobs = {}
    for part in re.split('[，,；;]', user):
        for role in ROLES:
            suffix = '档' if role == FAN else '色'
            pattern = (r'(?:把)?'+LABEL[role]+r'(?:调到|设为|调成|改成|设置成)'
                       r'(?:([%s])%s|(?:我的)?(偏好|上次)(?:的)?(?:档位|颜色)?)' %
                       (''.join(VALUES[role]), suffix))
            m = re.fullmatch(pattern, part.strip())
            if m:
                if role in jobs:
                    return {}
                jobs[role] = (part.strip(), m[1], m[2])
                break
        else:
            return {}
    return jobs


class Memory:
    """All state is local to one session. Read-before-write at a turn boundary."""
    def __init__(self):
        self.prefs = {}
        self.last = {}

    def edit(self, evidence, prediction, turn):
        if evidence is None:
            return 'none'
        role, value, label = evidence
        # An explicit correction cannot silently leave the obsolete value active.
        self.prefs.pop(role, None)
        if value is None:
            self.last.pop(role, None)
            return 'deleted'
        if prediction != label:
            return 'clarify'
        self.prefs[role] = dict(value=value, turn=turn)
        return 'updated'

    def view(self, role, key, layout):
        if layout == 'no_read':
            return {}
        if layout in ('early', 'late'):
            return {r: self.view(r, key, 'scoped') for r in ROLES}
        result = {}
        for field, db in [('偏好', self.prefs), ('上次', self.last)]:
            if role in db and (layout == 'scoped' or key == field):
                result[field] = db[role]
        return result

    def required(self, role, job, layout):
        _, explicit, key = job
        if explicit is not None or layout == 'no_read':
            return explicit
        db = self.prefs if key == '偏好' else self.last
        return db.get(role, {}).get('value')


def action(role, value):
    if value not in VALUES[role] or TOOL[role] not in LINKS[SKILL[role]]:
        raise ValueError('Invalid tool binding or value')
    kwargs = dict(level=int(value)) if role == FAN else dict(on=True, lightcolor=COLORS[value])
    return dict(name=TOOL[role], kwargs=kwargs)


class Router:
    """Classify once. Decide whether to finish from typed receipts, never free text."""
    @staticmethod
    def dispatch(route, jobs):
        return route in ROUTES and set(ROUTES[route]) == jobs.keys()

    @staticmethod
    def finish(route, status, steps):
        if status == 'done':
            expected = [TOOL[r] for r in ROUTES[route]]
            if [s['name'] for s in steps if s['ok']] != expected:
                return 'halt_incomplete'
            return 'complete'
        if status == 'error':
            return 'halt_error'
        if steps:
            return 'halt_unexpected'
        if status == 'clarify':
            return 'need_input'
        if status == 'stop':
            return 'cancelled'
        return 'complete' if status in ('chat', 'updated', 'deleted') else 'halt_unknown'


class Session:
    def __init__(self, api, pool, city, mode, template):
        self.api, self.pool, self.mode, self.template = api, pool, mode, template
        self.memory, self.chat, self.turn = Memory(), [], 0
        self.world = Episode(city, dict(profile='beijing', context_init_config={}))
        for i in SLOT.values():
            api.erase(i)

    def infer(self, role, user, memory=None):
        system = SYSTEM[role]
        if role in ROLES:
            block = '可读记录 '+dump(memory)+'\n'
            fixed = catalog(role)
            # Keep every byte of the two global views; swap only segment order.
            system += '\n'+(block+fixed if self.mode.layout == 'early' else fixed+block)
            user = '当前指令 '+user+'。只输出'+LABEL[role]+'的一个选项：'+'、'.join(OPTIONS[role])
        elif role == CHAT:
            user = dump({'近期闲聊': self.chat, '问题': user})
        else:
            user += ' →'
        prompt = self.template.replace('SYSTEM_BLOCK', system).replace('USER_BLOCK', user)
        ids = TOKENIZER.encode(prompt, add_special_tokens=False).ids
        grammar = 'root ::= ' + ' | '.join(map(dump, OPTIONS[role])) if role in OPTIONS else ''
        n = 40 if role == CHAT else 12
        if len(ids)+n+16 >= 8192:
            raise ValueError('Role prompt exceeds slot budget')
        result = self.api.run(ids, grammar, n=n, slot=SLOT[role], cache=self.mode.cache)
        if not self.mode.cache and result['cache_n']:
            raise RuntimeError('unexpected KV hit with cache disabled')
        return dict(role=role, slot=SLOT[role], prompt=prompt, view=memory, **result)

    def batch(self, calls):
        if self.mode.parallel and len(calls) > 1:
            futures = [self.pool.submit(self.infer, *args) for args in calls]
            return [f.result() for f in futures]
        return [self.infer(*args) for args in calls]

    def control(self, jobs, requests):
        calls = [(r, jobs[r][0], self.memory.view(r, jobs[r][2], self.mode.layout))
                 for r in ROLES if r in jobs]
        predictions = self.batch(calls)
        requests.extend(predictions)
        plan = []
        for p in predictions:
            r, value = p['role'], p['text']
            needed = self.memory.required(r, jobs[r], self.mode.layout)
            if needed is None or value != needed:
                return 'clarify', '请明确指定'+LABEL[r]+'。'
            plan.append((r, value, action(r, value)))
        # Validated proposals only. Commit in a stable order. No transaction rollback.
        replies = []
        for role, value, call in plan:
            i = len(self.world.steps)
            step = self.world.execute(normalized_tool_call(call, i), f'call_{i}')
            if not step['ok']:
                return 'error', '该步骤未执行成功。'
            receipt = step['receipt']['result']
            if role == FAN:
                assert receipt['fan_level'] == int(value)
            self.memory.last[role] = dict(value=value, turn=self.turn)
            replies.append(LABEL[role]+'已设为'+value+('档' if role == FAN else '色'))
        return 'done', '，'.join(replies)+'。'

    def run(self, raw):
        t0 = perf_counter()
        self.turn += 1
        start = len(self.world.steps)
        user = raw.strip().rstrip('。！!')
        if not user or len(user) > 512 or '<|' in user:
            raise ValueError('请输入不含模板标记的短句')
        evidence = preference(user)
        extract = not self.mode.selective or (evidence is not None and evidence[1] is not None)
        req = self.batch([(ROUTER, user), (MEMORY, user)] if extract else [(ROUTER, user)])
        route, prediction = req[0]['text'], req[1]['text'] if extract else None
        jobs = parse_command(user)
        # Every turn still enters the memory protocol. A deletion needs no prediction.
        edit = self.memory.edit(evidence, prediction, self.turn)
        if evidence:
            status = edit
            reply = {'updated': '已记住这项偏好。', 'deleted': '已清除此项偏好。',
                     'clarify': '未能确认新偏好，旧值已停用。'}[status]
        elif Router.dispatch(route, jobs):
            status, reply = self.control(jobs, req)
        elif re.fullmatch(r'取消|停止|不要操作.*|别动.*', user):
            status, reply = 'stop', '未执行车控。'
        elif route == CHAT and not jobs and not re.search('风量|氛围灯|记住|忘记|偏好', user):
            q = self.infer(CHAT, user)
            req.append(q)
            status, reply = 'chat', q['text'].strip()
            self.chat = (self.chat+[(user, reply)])[-2:]
        else:
            status, reply = 'clarify', '请确认要执行的操作。'
        # Terminal receipt guard: never re-dispatch a write or retry implicitly.
        finish = Router.finish(route, status, self.world.steps[start:])
        if finish.startswith('halt_'):
            status, reply = 'error', '操作未全部确认，已停止。'
        state = self.world.world.snapshot()
        elapsed = (perf_counter()-t0)*1000
        return dict(turn=self.turn, user=user, route=route, edit=edit, status=status,
                    reply=reply, finish=finish, stopped=finish in ('complete','cancelled','need_input'),
                    elapsed_ms=elapsed, requests=req,
                    preferences=self.memory.prefs.copy(), last=self.memory.last.copy(),
                    state=dict(fan=state['fan_level'], light=state['ambient']['color'],
                               on=state['ambient']['on']),
                    steps=[{k: s[k] for k in ('name', 'arguments', 'ok', 'receipt')}
                           for s in self.world.steps[start:]])

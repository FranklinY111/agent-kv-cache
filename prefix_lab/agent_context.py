"""One logical context per agent, independent of llama.cpp slot residency."""
from dataclasses import dataclass
import json
import re

from data import DIR, dump
from ordering import length
from retrieve import D

CONFIG = DIR / 'agent_context.json'
NAV, HVAC, EV, COM, BODY, LIGHT = '导航', '温控', '能源', '通信日程', '车身', '照明'


class NeedInput(Exception):
    """An incomplete action is never filled from the evaluation target."""


@dataclass(frozen=True)
class Budget:
    history_turns: int
    history_tokens: int
    prompt_tokens: int

    def __post_init__(self):
        if (any(type(n) is not int or n < 0 for n in vars(self).values())
                or not 1 <= self.prompt_tokens <= 8100):
            raise ValueError('Invalid role budget')


def budgets(path=CONFIG):
    cfg = json.loads(path.read_bytes())
    if cfg.keys() != set(D.values()):
        raise ValueError('Expected one budget for each TRACE domain')
    return {role: Budget(**v) for role, v in cfg.items()}


# A role sees the current clauses it owns. Conditions within a clause remain intact.
CUES = {
    LIGHT: r'近光|雾灯|照明|阅读灯|氛围|气氛灯',
    BODY: r'天窗|侧窗|车窗|驾窗|后窗|窗户|遮阳|尾门|后备|驾驶位的窗|玻璃窗|副驾窗|^确认$|^可以$|^确定$',
    EV: r'电量|电池|SOC|续航|剩.*电|留\d+%|充电时间|充到|充至|充满|充\d+分钟|估算充|到站|还剩.*电|剩余.*电',
    COM: r'拨|电话|号码|通讯录|联系|呼叫|邮件|草稿|发送|日程|日历|参会|会议时间|交流会|王萍|陈晨',
    HVAC: r'温区|温度|空调|风机|风速|风量|送风|出风|风口|循环|风向|加热|座椅|方向盘|除雾|AC|制冷|[\d.]度|挡风|前挡',
    NAV: r'导航|路线|目的地|终点|公里|去|前往|抵达|路径|里程|行驶|路段|最快|最短|充电站|直流|营业|出发|到哪|行程启动',
}


def project(text, roles):
    roles = list(dict.fromkeys(roles))
    if len(roles) == 1:
        return {roles[0]: text}
    chunks = {r: [] for r in roles}
    for part in re.split(r'[，。！？；,;]', text):
        hits = [r for r in roles if re.search(CUES[r], part, re.I)]
        if not hits:
            continue
        # A calendar destination and a call gated on navigation stay with their consumer.
        if COM in hits and NAV in hits:
            hits = [COM] if re.search('拨|电话|呼叫|王萍|陈晨', part) else [NAV]
        if EV in hits and NAV in hits and re.search('保留|留底|预留|SOC|续航|电量', part, re.I):
            hits = [EV]
        for r in hits:
            chunks[r].append(part)
    return {r: '。'.join(v) for r, v in chunks.items()}


# (producer, consumer, max age in user turns). The values are typed by the
# operation that creates them, never inferred from text summaries.
EDGES = {
    'event_location': (COM, NAV, 0),
    'attendees': (COM, COM, 1),
    'planned_routes': (NAV, NAV, 1),
    'charge_routes': (EV, NAV, 1),
    'navigation_started': (NAV, COM, 0),
    'contact': (COM, COM, 1),
    'draft': (COM, COM, 1),
    'soc': (EV, EV, 1),
    'window_target': (BODY, BODY, 1),
    'trunk_pending': (BODY, BODY, 1),
    'fog_pending': (LIGHT, LIGHT, 1),
    'ac_off': (HVAC, BODY, 0),
}


class Context:
    """Instantiate once per dialogue and condition. No global conversation state."""

    def __init__(self, limits, shared=False):
        self.limits, self.shared = limits, shared
        self.history, self.facts = [], {}
        self.turn = -1

    def begin(self, user, skills):
        self.turn += 1
        self.user = user
        self.skills = {r: [s for s in skills if D[s] == r] for r in dict.fromkeys(D[s] for s in skills)}
        self.parts = project(user, self.skills)
        # For a charging itinerary the EV planner owns the trip. The POI skill
        # gets just the search clause, and returns a station to this controller.
        if 'ev-trip-plan' in skills and set(self.skills) == {EV, NAV}:
            self.parts[EV] = user
        self.imports = {r: {} for r in self.skills}
        self.facts = {k: v for k, v in self.facts.items() if self.turn - v[0] <= EDGES[k][2]}
        self.history = [e for e in self.history if self.turn - e[0] <= self.limits[e[1]].history_turns
                        or (self.shared and self.turn - e[0] <= 2)]

    def publish(self, role, key, value):
        if role != EDGES[key][0] or role not in self.skills:
            raise ValueError(key)
        self.facts[key] = self.turn, value

    def require(self, role, key):
        if role != EDGES[key][1] or role not in self.skills:
            raise ValueError(key)
        if key not in self.facts:
            raise NeedInput('缺少依赖 ' + key)
        stamp, value = self.facts[key]
        self.imports[role][key] = {'turn': stamp, 'value': value}
        return value

    def remember(self, role, skill, summary):
        if skill not in self.skills[role]:
            raise ValueError(skill)
        self.history.append((self.turn, role, skill, summary))

    def view(self, role):
        limit = self.limits[role]
        history = []
        for t, owner, skill, item in reversed(self.history):
            if self.shared:
                if self.turn - t > 2:
                    continue
            elif owner != role or skill not in self.skills[role] or self.turn - t > limit.history_turns:
                continue
            row = [t, skill, item]
            if length(dump([row] + history)) > (768 if self.shared else limit.history_tokens):
                break
            history.insert(0, row)
        return {'相关记录': history, '必要依赖': self.imports[role],
                '当前指令': self.user if self.shared else self.parts[role]}

    def render(self, template, role, system, task):
        view = self.view(role)
        while True:
            user = dump(view) + '\n' + task
            prompt = template.replace('SYSTEM_BLOCK', system).replace('USER_BLOCK', user)
            if length(prompt) <= self.limits[role].prompt_tokens:
                return prompt
            if not view['相关记录']:
                raise NeedInput('必要上下文超出预算')
            view['相关记录'].pop(0)

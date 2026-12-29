"""Role-scoped verification with two actual llama.cpp slots."""
from collections import OrderedDict
from data import dump
from ordering import TOKENIZER


class Verifier:
    def __init__(self, api, template, slots):
        self.api, self.template, self.slots = api, template, slots
        self.resident = OrderedDict()
        self.requests = []
        for i in range(slots):
            api.erase(i)

    def __call__(self, ctx, role, question, choices):
        system = (f'你是座舱{role}助手。只根据当前指令和必要依赖选择参数。'
                  '旧记录仅用于消解指代。直接输出选项原文。')
        task = '技能 ' + ' '.join(ctx.skills[role]) + '\n' + question + ' 选项 ' + '、'.join(choices)
        if '最快' in choices or '外循环' in choices:
            example = ('“走最短路线”提取“最短”，“用最快方案”提取“最快”。' if '最快' in choices
                       else '“切到自动循环”提取“自动循环”，“改用内循环”提取“内循环”。')
            system = (f'你负责提取座舱{role}指令中的关键词。严格抄写当前指令里的词，旧记录仅用于消解指代。'
                      '例如' + example + '\n可选值 ' + '、'.join(choices) + '\n本轮技能 ' + ' '.join(ctx.skills[role]))
            task = '从当前指令中提取' + question + '仅回答一个词。'
        prompt = ctx.render(self.template, role, system, task)
        ids = TOKENIZER.encode(prompt, add_special_tokens=False).ids
        if role in self.resident:
            slot = self.resident.pop(role)
        elif len(self.resident) == self.slots:
            _, slot = self.resident.popitem(last=False)
            self.api.erase(slot)
        else:
            slot = len(self.resident)
        self.resident[role] = slot
        grammar = 'root ::= ' + ' | '.join(map(dump, choices))
        q = self.api.run(ids, grammar, n=12, slot=slot)
        if not any(r['role'] == role for r in self.requests) and q['cache_n']:
            raise RuntimeError('unexpected KV in cold role')
        self.requests.append(dict(role=role, turn=ctx.turn, question=question, slot=slot,
                                  choices=choices, prompt=prompt, **q))
        return q['text']

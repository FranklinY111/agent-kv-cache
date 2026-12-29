# 从一句车窗指令读懂 context_run.py

[原文件](context_run.py) · [六个角色的配置](agent_context.json) · [项目的上下文说明](CONTEXT.md) · [已有实验的逐请求对照页](context_compare.html)

这份讲解对应 [context_run.py](context_run.py) 的 149 行版本。每个带行号的小节先放原代码，再讲它拿到什么、做了什么、把结果交给谁。额外写的简化示例会单独标明。

程序拿到一段事先写好的对话，让车载助手在模拟器里实际调用工具，再把动作和车况与参考答案逐轮比较。同一段对话可以用三种方式各跑一次，观察模型看到的信息如何影响选择和耗时。全程使用模拟车。

## 先看两轮车窗和空调指令

下面用的是项目已归档的 `TRACE-DIALOGUE-0004-V1`。对话只有两轮。

> 第 1 轮　先停一下AC，四扇侧面车窗各设50%开度，风机档位定在1档。
>
> 第 2 轮　把全车四扇侧窗全部关闭，送风方向用吹脸，循环模式调到自动循环。

这里有三个不同大小的单位。

| 单位 | 代码里的名字 | 本例 |
|---|---|---|
| 一段对话 | `case` | 同一辆模拟车接连处理两句话 |
| 一轮 | `turn` | 用户说一句，程序处理一次。一句里可以有多个要求 |
| 一步 | `step` | 调用一次工具，例如读取空调状态，或者把车窗开到 50% |

如果按规则执行，完整记录是下面这样。Python 习惯从 0 开始编号。

| 轮次 | 工具编号 | 工具名 | 这一步做了什么 |
|---|---|---|---|
| 第 1 轮 | `call_0` | `set_air_conditioning` | 关闭制冷 |
| | `call_1` | `get_climate_settings` | 再查一次，确认 AC 已关。这时循环模式已经是 `AUTO` |
| | `call_2` | `open_close_window` | 所有侧窗开到 50% |
| | `call_3` | `set_fan_speed` | 把风机设为 1 档 |
| 第 2 轮 | `call_4` | `open_close_window` | 所有侧窗关到 0% |
| | `call_5` | `set_fan_airflow_direction` | 风向设为吹脸 |
| | `call_6` | `set_air_circulation` | 显式设置自动循环 |

**为什么最后一步值得留意？** 第一轮就查到车已经处于自动循环。假如第二轮漏掉最后一步，车况仍可能完全符合目标。后面读到第 72–73 行时，你就能判断程序会给这轮打什么分。

### 三种模式哪里不同

三个模式都先选技能、拆句，具体动作都由同一套 Python 代码安排。在有候选项的步骤，代码还可以请本地模型做一道选择题。例如“使用哪种循环？”有外循环、内循环、自动循环三个选项。

| `mode` | 做选择时谁参与 | 模型可以看到什么 |
|---|---|---|
| `rules` | 直接采用规则解析的结果 | 不发模型请求 |
| `shared` | 规则解析，再请模型复核 | 本轮完整原话，允许跨角色查看本轮及前两轮的工具摘要，受长度限制 |
| `scoped` | 规则解析，再请模型复核 | 该角色的指令片段、同角色且本轮也在用的技能摘要，以及明确交给该角色的必要信息 |

两个有模型的模式都会提供相应的必要依赖，模型选择与规则冲突时会中断本轮。“共享”也有长度和轮数上限。六个角色共用本地模型。一个角色可以有好几个技能，每个技能也可能用到好几个工具。比如“温控”是角色，`climate-fan-speed` 是技能，`set_fan_speed` 是工具。

### 第一次读建议从哪里开始

[程序入口](#part7) → [检查工具](#part2) → [模拟一段对话](#part3) → [对照评分](#part4) → [开发检查](#part5) → [三组实验](#part6) → [准备数据](#part1)

| 想弄清的事 | 对应行 |
|---|---|
| 启动时走哪条路 | 134–149 |
| 工具怎么读到车况 | 19–24 |
| 一句话怎么变成几步动作 | 27–56，尤其是 40–54 |
| 为什么车况正确却没通过 | 59–77 |
| 怎样一次检查很多段对话 | 80–96 |
| 三个模式怎样公平地做同一批题 | 99–131 |
| 从哪里拿数据和其他功能 | 1–16 |

下面按源码顺序讲。看到 `def` 时，先把它理解为“定义一个以后能用的动作”。Python 在读到定义时记下函数，遇到调用才会执行缩进的函数体。文件末尾的分支决定先调用谁。

<a id="part1"></a>

## 一、准备工具和数据

### 先认几个常见的 Python 符号

| 写法 | 怎么读 |
|---|---|
| `x = 2` 和 `x == 2` | 前者把 2 存到变量 `x`，后者检查 `x` 是否等于 2 |
| `[]` 和 `[4, 5]` | 空列表和有两项的列表。列表里的元素有顺序 |
| `{"level": 1}` | 字典。用名字 `level` 就能查到对应的值 1 |
| `a[0]` 和 `a["name"]` | 对列表按位置取第一项，对字典按名字取值 |
| `world.steps` 和 `world.execute(...)` | 点号表示从对象上取东西。前者取记录，后者调用这个对象能做的动作 |
| `True`、`False`、`None` | 真、假、当前没有值 |
| 行首缩进 | 同一层的一组语句，常用来表示属于哪个函数、循环或分支 |

### 第 1–9 行　引入 Python 自带的工具

```python
"""Closed-loop agent context experiment on independent simulator worlds."""
import argparse
from collections import Counter
import gzip
import json
import random
from pathlib import Path
import sys
import time
```

第 1 行的 `"""..."""` 是文件说明，称为模块文档字符串。这里的“闭环”可以从开窗例子理解。程序先关 AC，再查回执确认 AC 已关，确认通过后才开窗。后面的动作可以取决于前面拿到的结果。文件开头的说明还可以用 `__doc__` 读出来，第 135 行会用到它。

| 名称 | 在这个文件里负责什么 |
|---|---|
| `argparse` | 看懂命令行里的 `--smoke`、`--dev` 等选项 |
| `Counter` | 按类别计数。重复做了两次相同的操作，就记两次 |
| `gzip` | 把大量运行记录压缩保存 |
| `json` | 把工具参数字典变成便于比较的文本 |
| `random` | 以给定种子打乱模式的先后顺序 |
| `Path` | 把目录和文件名组合成路径 |
| `sys` | 调整 Python 查找其他模块的目录 |
| `time` | 测量处理一轮或一批对话用了多久 |

`import time` 表示把整个模块拿来，用时写 `time.perf_counter()`。`from collections import Counter` 表示直接取出其中的 `Counter`，用时写 `Counter()`。

### 第 10–16 行　引入项目里的其他文件

```python
from data import WF, OUT, groups, split, write, dump, refs, sample
from agent_context import Context, NeedInput, budgets, CONFIG
from skill_router import SkillRouter
from cockpit_actions import Actions

sys.path.insert(0, str(WF))
from harness_runner import City, Episode, normalized_tool_call, reference_checks, TOOL_CATALOG
```

| 看哪里 | 里面的名字 | 用途 |
|---|---|---|
| [data.py](data.py) | `WF`、`OUT` | 分别指向工作流目录和 `prefix_lab/results` |
| [data.py](data.py) | `groups`、`split`、`sample`、`refs` | 按任务分组、划分开发和候选数据、抽样、取参考答案 |
| [data.py](data.py) | `write`、`dump` | 前者把数据写到文件，后者只返回紧凑的 JSON 字符串 |
| [agent_context.py](agent_context.py) | `Context`、`NeedInput`、`budgets`、`CONFIG` | 管理角色能看到的信息、定义可记录的中断、读取各角色的长度限制、指定默认配置路径 |
| [skill_router.py](skill_router.py) | `SkillRouter` | 根据用户的话选择技能 |
| [cockpit_actions.py](cockpit_actions.py) | `Actions` | 解释指令、检查条件、组织具体动作 |
| [harness_runner.py](../outputs/TRACE_Cockpit_Workflow_v1/harness_runner.py) | `City`、`Episode` | 加载城市数据，为一段对话建立独立模拟环境 |
| 同上 | `normalized_tool_call`、`reference_checks`、`TOOL_CATALOG` | 统一工具请求格式，做基础评分，查工具属于读取还是写入 |

第 15 行解决的是文件位置问题。`harness_runner.py` 在 `outputs/TRACE_Cockpit_Workflow_v1` 里面。`str(WF)` 把路径对象转为字符串，`insert(0, ...)` 把它插到当前 Python 进程的模块搜索列表最前面。于是下一行能按模块名导入它。

<a id="part2"></a>

## 二、先确认最基本的工具能用

### 第 19–24 行　smoke()

```python
def smoke():
    case = groups()[split()[0][0]][0]
    world = Episode(City.load(), case)
    step = world.execute(normalized_tool_call({'name': 'get_climate_settings'}, 0), 'call_0')
    assert step['ok'] and 'fan_level' in step['receipt']['result']
    write(OUT / 'context_smoke.json', step)
```

`smoke` 叫“冒烟测试”，先做一次很短的检查。

**第 20 行的三个 `[0]` 分别取了什么？** 下面是把这行拆开的等价写法，便于观察每个变量。

```python
all_cases = groups()                  # 按任务编号分组
dev_ids, pool_ids = split()           # 拆成开发组和候选组
first_id = dev_ids[0]                 # 开发组的第一个任务编号
variants = all_cases[first_id]        # 找到这个任务的 5 种说法
case = variants[0]                    # 取第一种说法
```

`split()[0]` 先取开发组，第二个 `[0]` 取组里的第一个编号，最外层末尾的 `[0]` 再取该编号的第一个变体。中间的 `groups()[编号]` 用的是字典的键，可把它想成用学号查学生。

- 第 21 行先用 `City.load()` 加载城市数据，再用案例中的初始设置创建模拟器。
- 第 22 行先整理读取空调的请求，再执行。这里固定调用 `get_climate_settings`，没有解析案例里的用户话语。`call_0` 是本次调用的编号。
- 第 23 行的 `assert` 表示“检查这个条件成立”。`and` 左边检查调用成功，右边检查结果里有 `fan_level` 这个字段。左边为假就不再计算右边。正常运行时检查失败会抛出 `AssertionError`。
- 第 24 行把整条调用记录写到 [context_smoke.json](results/context_smoke.json)。`OUT / 'context_smoke.json'` 里的斜杠表示拼接路径。

从已有文件节选少量字段，把嵌套字典展开看。

```python
step = {
    'ok': True,
    'receipt': {
        'status': 'SUCCESS',
        'result': {'fan_level': 2, 'driver_c': 22}
    }
}
```

`step['receipt']['result']['fan_level']` 的读法是依次进入“回执 → 结果 → 风机档位”，最后得到 `2`。第 23 行只要求存在档位字段，换成 3 档也能通过。

<a id="part3"></a>

## 三、核心函数 simulate()，跑完一段对话

### 第 27–30 行　准备这段对话的环境

```python
def simulate(city, case, router, limits, mode, decide=None):
    world = Episode(city, case)
    ctx = Context(limits, shared=mode == 'shared')
    turns = []
```

`def simulate(...)` 定义函数，括号里的名字是调用者交给它的参数。

| 参数 | 可以怎样理解 |
|---|---|
| `city` | 加载好的城市数据，可以供不同案例复用 |
| `case` | 具体哪段对话，里面有编号、初始车况配置和一串用户指令 |
| `router` | 用来判断每句指令需要哪些技能的对象 |
| `limits` | 各角色可看多少轮历史、能用多少 token。token 是模型读入文字时切分出的单位 |
| `mode` | 本次使用哪种实验设置 |
| `decide=None` | 可选的复核器。调用时省略这个参数，就使用默认值 `None`，表示没有复核器 |

第 28 行新建 `Episode`，第 29 行新建 `Context`。两个对象各管一件事。

- `world` 管模拟车的状态和已经发生的动作，例如“车窗目前开了 50%”。
- `ctx` 管这段对话中角色可以使用的信息，例如“温控已经确认 AC 关闭，可以告诉车身角色”。清空可选历史不会把车窗复位。
- `turns = []` 建立空列表，随后每处理一句话，就在列表末尾加一份记录。

第 29 行看起来有很多等号，读的时候可以先算右边。

```python
is_shared = (mode == 'shared')     # 比较，得出 True 或 False
ctx = Context(limits, shared=is_shared)
```

`==` 用来比较，`shared=...` 通过名字传入参数，最左边的 `ctx = ...` 把创建好的对象保存到变量。`scoped` 和 `rules` 在这里都得到 `False`，它们的差异要看第 123 行有没有提供复核器。

**为什么这三行放在 `for` 外面？** 同一段对话里，第 2 轮要接着第 1 轮的车况继续。换模式时会重新调用 `simulate`，从相同的初始配置创建另一辆模拟车，所以第一种模式关过的窗户不会影响下一种模式。

### 第 32–38 行　定义以后调用工具时要走的步骤

```python
    def execute(skill, name, kwargs):
        i = len(world.steps)
        step = world.execute(normalized_tool_call({'name': name, 'kwargs': kwargs}, i), f'call_{i}')
        step['skill'] = skill
        if not step['ok']:
            raise NeedInput('工具错误 ' + name)
        return step['receipt']['result']
```

这是函数里面的函数，叫“嵌套函数”。定义好时还没操作任何车窗。它可以直接使用外层的 `world`。等第 45 行把它交给 `Actions`，动作代码需要工具时才会回来调用它。

以本例的第 3 步为例，传进来的值相当于下面这样。

```python
skill = 'windows-open-and-position'           # 哪个技能发起
name = 'open_close_window'                    # 具体使用哪个工具
kwargs = {'window': 'ALL', 'percentage': 50}  # 工具要用的参数
```

1. 第 33 行用 `len` 统计已经执行了几步。前面有 2 步，所以 `i = 2`。
2. 第 34 行从内往外读。`normalized_tool_call(...)` 将名称和参数整理成模拟器接受的格式。`f'call_{i}'` 中的 `{i}` 会替换成数字，得到 `'call_2'`。`world.execute(...)` 执行并返回一条记录。
3. 第 35 行给这条记录补上技能名。模拟器的 [Episode.execute](../outputs/TRACE_Cockpit_Workflow_v1/harness_runner.py#L89) 已经把同一个字典放进了 `world.steps`。所以给 `step` 增加字段后，列表里也能看到它，无需再 `append` 一次。
4. 第 36–37 行发现 `ok` 为假就 `raise`，也就是抛出一个 `NeedInput` 异常。失败的工具调用已经留下记录。
5. 第 38 行用 `return` 把回执中的具体结果交还给动作代码。调用者可以继续根据结果做判断，完整的调用过程仍在 `world.steps` 里。

`kwargs` 在这里是一个普通字典形参。另一个文件的 [Actions.call](cockpit_actions.py#L52) 用 `**kwargs` 把 `window='ALL', percentage=50` 这类具名参数先收集成字典，再交给这里。

### 第 40–46 行　读一句话，分配技能，准备执行

```python
    for user in case['user_turns']:
        t0 = time.perf_counter()
        offset = len(world.steps)
        skills, similarity = router.route(user)
        ctx.begin(user, skills)
        action = Actions(ctx, router, execute, decide, world.public_context()['clock'])
        error = None
```

`case['user_turns']` 是装着用户原话的列表。`for user in ...` 每次取出一句，保存到 `user`。第 41–54 行都缩进在循环里，两句话就走两遍。

**第 41–42 行记住两个起点。** `t0` 是本轮开始的计时读数，`offset` 是开始时已经有的工具记录条数。它们分别回答“这一轮花了多久”和“这一轮从第几条工具记录开始”。

**第 43 行挑技能。** [route()](skill_router.py#L32) 查找相似的开发样例，返回两个值。左边用两个变量分别接住它们，这叫解包。第一轮得到的结果可以简写为以下形式。

```python
skills = ('climate-air-conditioning', 'windows-open-and-position', 'climate-fan-speed')
similarity = 0.9999999999999994
```

三个技能对应空调、车窗和风机。`similarity` 是文本匹配分数，不能当作任务正确率。当前路由器在最佳分数低于 `0.25` 时返回空技能序列，随后动作代码会报告“未找到技能”。

**第 44 行更新上下文。** [ctx.begin()](agent_context.py#L93) 增加轮次、按角色归类技能、给角色分句、清理过期信息。第一轮 `ctx.parts` 的实际内容如下。

```python
{
    '温控': '先停一下AC。风机档位定在1档',
    '车身': '四扇侧面车窗各设50%开度'
}
```

三个技能归到两个角色。`shared` 也会产生这个分句字典。是否把完整原话放进**模型输入**，要等 [ctx.view()](agent_context.py#L126) 选择。单看日志中的 `parts` 分辨不出模型最终看到了什么。

**第 45 行创建动作对象。** `Actions` 拿到上下文、路由器、调用工具的函数、可选复核器和模拟世界的时钟。`execute` 没加括号，意思是“把这个函数交给你，以后需要时再调用”。`world.public_context()['clock']` 是模拟车所处的日期时间，用来处理“今天”等指令，跟计时器 `t0` 用途不同。

第 46 行让每轮都从 `error = None` 开始，上一轮的错误不会自动带到下一轮。

### 第 47–51 行　执行动作，记录可预期的中断和耗时

```python
        try:
            action.run(skills)
        except NeedInput as problem:
            error = str(problem)
        elapsed = 1000 * (time.perf_counter() - t0)
```

第 48 行只有一行，却会触发很多工作。下面以开窗为例，把跨文件调用展开。

```text
action.run(skills)                 根据角色分配工作
  → Actions.climate(...)          温控关闭 AC 并发布 ac_off
  → Actions.body(...)             车身拿到 ac_off，再查车况确认
    → Actions.call(...)           检查技能是否允许调用开窗工具
      → execute(...)              回到本文件第 32 行的函数
        → world.execute(...)      模拟器执行开窗，保存并返回记录
    ← Actions.call(...)           保存一份相关结果摘要
```

需要模型复核的选择题走 [Actions.pick()](cockpit_actions.py#L63)。它先检查规则解析出的答案是否在候选里。有复核器时，再调用模型，两者不一致会抛出 `NeedInput`。

在归档的 `scoped` 版本里，第 2 轮已经关窗、把风向设为吹脸。用户要求自动循环，模型却选了内循环。代码发现冲突，跳到 `except`，将错误文字保存为 `选择与显式约束冲突 使用哪种循环？`。**它没有调用设置内循环的工具，也没有撤销已完成的两步。**

`except NeedInput as problem` 只处理这类异常。它会继续记下本轮，若还有下一句就进入下一轮。程序没有在这里向人提问或重试。其他异常，例如意外的 `ValueError`，仍会向外传递。

第 51 行再读一次计时器，减去开始读数。若相差 `0.057` 秒，乘以 1000 就是 `57` 毫秒。计时包括路由、准备上下文和执行动作，若有模型复核也算进去。下一行保存轮末快照的时间不计入这个数。

### 第 52–56 行　记下这一轮，再返回整段对话

```python
        turns.append(dict(user=user, skills=skills, similarity=similarity, parts=ctx.parts,
                          imports=ctx.imports, steps=world.steps[offset:], error=error,
                          elapsed_ms=elapsed, state_after=world.world.snapshot()))
    return dict(case_id=case['case_id'], mode=mode, turns=turns, completed=True,
                final_state=world.world.snapshot(), tool_trace=world.steps)
```

`dict(user=user, ...)` 是创建字典的写法，相当于 `{'user': user, ...}`。左边的 `user` 表示要保存的字段名，右边的 `user` 是当前变量里的那句话。`turns.append(...)` 把这份字典加到列表末尾。

| 字段 | 记录什么 |
|---|---|
| `user`、`skills`、`similarity` | 原话、选中的技能、路由相似度 |
| `parts` | 本轮各角色分到的指令 |
| `imports` | 各角色在动作中实际取用的必要事实。第一轮车身取用了温控发来的 `ac_off=True`，与文件开头的 `import` 语句无关 |
| `steps` | 只取本轮的工具记录 |
| `error`、`elapsed_ms` | 中断原因或 `None`，本轮耗时，单位为毫秒 |
| `state_after` | 轮末车况快照。外层 `world` 是管理对话的 `Episode`，内部 `world.world` 才是保存车况的模拟世界 |

**看懂 `world.steps[offset:]` 就能分清“本轮”和“整段”。** 这里用编号代替完整字典演示切片。

```python
steps = [0, 1, 2, 3]              # 第 1 轮结束
offset = len(steps)               # 第 2 轮开始，offset 是 4
steps.extend([4, 5, 6])           # 第 2 轮又做了 3 步
print(steps[4:])                  # [4, 5, 6]
print(steps)                      # [0, 1, 2, 3, 4, 5, 6]
```

方括号里的冒号表示切片，`[4:]` 从下标 4 一直取到末尾。换成中断的 `scoped` 版本，第二轮只得到 `[4, 5]`。

第 55 行 `return` 的缩进退回到和 `for` 相同的位置，等所有用户指令都处理过才返回。结果中 `turns` 保留分轮记录，`tool_trace` 是整段工具列表，`final_state` 是最终车况，`case_id` 和 `mode` 用来认出是哪次实验。

**`completed=True` 表示已经走完用户指令列表。** 某轮捕获了 `NeedInput`，仍然可以返回 `completed=True`。要判断做对了多少，继续看评分。

<a id="part4"></a>

## 四、做完题以后如何评分

### 第 59–61 行　writes() 数一数做了哪些修改

```python
def writes(steps, field):
    return Counter((a['name'], json.dumps(a[field], sort_keys=True)) for a in steps
                   if a.get('ok', True) and TOOL_CATALOG[a['name']]['kind'] == 'write')
```

读取空调档位是读操作。把风机调成 1 档是写操作，会给模拟车发出改变设置的指令。即使风机原本已经是 1 档，这条设置指令仍然算一次写操作。

原代码把筛选和计数压在两行里。展开后可以写成这样。

```python
def writes(steps, field):
    counts = Counter()
    for a in steps:
        if not a.get('ok', True):
            continue
        if TOOL_CATALOG[a['name']]['kind'] != 'write':
            continue
        args_text = json.dumps(a[field], sort_keys=True)
        key = (a['name'], args_text)
        counts[key] += 1
    return counts
```

- `a` 是当前这一条调用。`get('ok', True)` 会在缺少 `ok` 时使用默认值 `True`。参考调用通常没有 `ok`，也能用同一函数统计。
- `continue` 表示跳过眼前这条，继续看下一条。原代码用末尾的 `if` 达到这个效果。
- `field` 指定去哪个字段找参数。实际调用用 `arguments`，参考调用用 `kwargs`。
- `json.dumps(..., sort_keys=True)` 把字典变成键名按顺序排列的字符串。字典本身不能当 `Counter` 的键。排好序后，两份只在书写顺序上不同的参数会得到相同的文本。
- `(工具名, 参数文本)` 作为一对一起计数。把车窗设为 0% 和设为 50% 会分开计数，相同操作调用两次也不会被算成一次。

### 第 64–67 行　把实际、参考和评分表逐轮对齐

```python
def evaluate(record, gold):
    checks = reference_checks(record, gold)
    for turn, truth, check in zip(record['turns'], gold['turns'], checks['turns'], strict=True):
        steps, target = turn['steps'], truth['calls']
```

`record` 是刚才 `simulate` 的实际结果。`gold` 是这段对话的参考答案。`reference_checks` 先做基础检查，返回整段结论和每一轮的检查结果。

`zip` 像把三列并排放在一起。第一次循环同时取实际第 1 轮、参考第 1 轮和第 1 轮的评分表。第二次循环同时取三者的第 2 轮。`strict=True` 要求这三列等长，否则会报错。这里的 `strict` 是 Python 对长度的要求，与第 72 行定义的任务得分是两件事。

第 67 行把实际调用列表取名为 `steps`，把参考要求的调用列表取名为 `target`。

### 第 68–74 行　补充五项评分，再挂到本轮记录上

```python
        check.update(extra_writes=sum((writes(steps, 'arguments') - writes(target, 'kwargs')).values()),
                     skills_match=list(turn['skills']) == truth['skills'],
                     first_name=bool(steps) and steps[0]['name'] == target[0]['name'],
                     names=[s['name'] for s in steps] == [s['name'] for s in target],
                     strict=not turn['error'] and check['all_tools_succeeded'] and check['exact_tool_sequence']
                            and check['reference_state_match'])
        turn['score'] = check
```

`check.update(...)` 在已有评分字典里增加字段。先看第 68 行最里面的减法。

```python
actual = writes(steps, 'arguments')
expected = writes(target, 'kwargs')
extra = actual - expected
extra_writes = sum(extra.values())
```

`Counter` 相减只保留大于 0 的差。假设标准要求关窗 1 次、设置自动循环 1 次，实际关窗 2 次、设置自动循环 0 次，关窗多出 1 次，自动循环少了 1 次。相减只留下多出的那 1 次，两者不会互相抵消。因此，**`extra_writes = 0` 仍可能漏做操作。**

| 字段 | 怎样读这行 Python | 判断的事情 |
|---|---|---|
| `extra_writes` | 对多出的次数求和 | 有多少次额外的成功写操作 |
| `skills_match` | 把实际技能转成列表后用 `==` 比较 | 技能和顺序是否一致 |
| `first_name` | `bool(steps)` 先看实际列表非空，再比两边第一项的名称 | 第一个工具是否选对，假定参考列表有第一项 |
| `names` | `[s['name'] for s in steps]` 从每一步提取工具名，再按顺序比 | 是否用了相同的工具序列，忽略参数 |
| `strict` | 用 `and` 串起四个条件 | 四个条件都满足才通过 |

`strict` 的四个条件分别是本轮没有记录错误、实际调用的工具全部成功、工具名称和参数按顺序与参考完全一致、轮末状态符合参考状态里指定的字段。基础检查来自 [reference_checks()](../outputs/TRACE_Cockpit_Workflow_v1/harness_runner.py#L141)。`goal_state_match` 另看用户目标字段。`skills_match` 和 `goal_state_match` 都没有直接写进第 72–73 行的表达式。

第 74 行把评分表放进实际轮次字典。以后可以通过 `record['turns'][1]['score']['strict']` 查到第 2 轮是否严格通过。

**回到开头的例子。** 从 [已有评分记录](results/314159/context_v2/checks.jsonl) 里查找 `TRACE-DIALOGUE-0004-V1`，只看第 2 轮。

| 检查项 | `rules` | `shared` | `scoped` |
|---|---|---|---|
| 复核模型选了什么 | 没有请求 | 自动循环 | 内循环，被规则拦下 |
| 实际执行了几步 | 3 | 3 | 2 |
| 已调用的工具都成功 `all_tools_succeeded` | 是 | 是 | 是 |
| 达到目标车况 `goal_state_match` | 是 | 是 | 是 |
| 符合参考车况 `reference_state_match` | 是 | 是 | 是 |
| 额外写入 `extra_writes` | 0 | 0 | 0 |
| 工具和参数完全一致 `exact_tool_sequence` | 是 | 是 | 否 |
| 严格通过 `strict` | 是 | 是 | 否 |

最后一列很重要。两个已经发出的调用都成功了，未发出的那一个不算工具执行失败。车原本就在自动循环，目标也达成了。但本轮记录了冲突，还少了规定的最后一步。单看这一个案例无法判断哪种模式整体更好。

### 第 75–77 行　保留评分，去掉重复记录

```python
    record['checks'] = {k: v for k, v in checks.items() if k != 'turns'}
    del record['tool_trace'], record['final_state']
    return record
```

第 75 行是字典推导式。`checks.items()` 每次给出一个键 `k` 和一个值 `v`。把键不等于 `'turns'` 的项目收集成新字典，放入 `record['checks']`。分轮评分已经在第 74 行保存过了。

第 76 行移除整段的工具列表和最终状态。每一轮仍保留 `steps` 和 `state_after`，可以回看。第 77 行返回整理后的记录。

这里会直接改动传进来的 `record`。如果还要查看整段的 `tool_trace`，可以在调用 `evaluate` 之前看。离线评分读取的是解压到内存里的对象，因此这行 `del` 不会删除硬盘上原始压缩文件中的字段。

<a id="part5"></a>

## 五、devcheck() 如何批量检查规则

### 第 80–85 行　准备开发数据和输出文件

```python
def devcheck():
    dev = split()[0]
    cases, gold = groups(), refs(set(dev))
    router, city, limits = SkillRouter(), City.load(), budgets()
    counts = Counter()
    with (OUT / 'context_dev.jsonl').open('w', encoding='utf8') as f:
```

[data.py](data.py#L48) 把 1000 个任务按固定方式分成 300 个开发任务和 700 个候选任务，每个任务有 5 种对话变体。开发检查会遍历 `300 × 5 = 1500` 段对话，每段可以有多轮。

- 第 81–82 行拿开发任务编号、全部分组和开发任务的参考答案。`set(dev)` 把编号列表变成适合检查成员是否存在的集合。
- 第 83 行在循环前创建一次路由器、加载一次城市和默认预算。`budgets()` 使用 [agent_context.json](agent_context.json)。这里没有读取命令行的 `args.config`。
- 第 84 行创建空计数器。
- 第 85 行打开开发检查明细。`with` 保证离开代码块时关闭文件，`as f` 给打开的文件取个短名字。`'w'` 表示写入并清空同名旧文件的内容。`utf8` 让中文按 UTF-8 保存。

### 第 86–90 行　每段模拟一次，再逐轮累计

```python
        for case in (item for key in dev for item in cases[key]):
            key = case['supervision_id']
            result = evaluate(simulate(city, case, router, limits, 'rules'), gold[key])
            for t, truth in zip(result['turns'], gold[key]['turns']):
                counts.update(turns=1, **t['score'])
```

第 86 行的两个 `for` 可以从左往右拆开。下面写成普通双层循环，分别用 `task_id` 和 `case` 表示任务编号和这个任务的某个变体。

```python
for task_id in dev:
    for case in cases[task_id]:
        key = case['supervision_id']
        record = simulate(city, case, router, limits, 'rules')
        result = evaluate(record, gold[key])
        for t, truth in zip(result['turns'], gold[key]['turns']):
            counts.update(turns=1, **t['score'])
```

`case_id` 标识具体变体，例如 `TRACE-DIALOGUE-0004-V1`。`supervision_id` 标识这几种变体共用的任务，例如 `TRACE-DIALOGUE-0004`。找参考答案时用后者。

第 88 行先调用 `simulate`，再把结果交给 `evaluate`。前者没有拿到本题的 `gold[key]`。路由器另外使用开发样例建立技能索引，所以开发集通过率适合检查程序行为，不能直接当成对任意新指令的准确率。

第 90 行 `**t['score']` 把字典里的各项展开成具名参数。假设评分只有 `{'strict': True, 'extra_writes': 0}`，这行就相当于 `counts.update(turns=1, strict=True, extra_writes=0)`。`Counter.update` 做累加，`True` 按 1 计、`False` 按 0 计。每轮 `turns` 加 1，严格通过才给 `strict` 加 1。

### 第 91–96 行　只把未通过的轮次写入明细

```python
                if not t['score']['strict']:
                    observed = [(a['name'], a['arguments']) for a in t['steps']]
                    expected = [(a['name'], a['kwargs']) for a in truth['calls']]
                    f.write(dump([t['user'], t['error'], t['parts'], observed, expected, t['score']]) + '\n')
    print(counts)
    write(OUT / 'context_dev.json', counts)
```

第 91 行 `if not ...` 只在严格评分为假时进入。第 92–93 行把实际和参考动作都整理成一串“工具名、参数”对。第 94 行按顺序写入原话、错误、角色分句、实际调用、预期调用和评分。`dump` 负责转成一行 JSON，`'\n'` 加一个换行符。JSONL 文件每行都有一份可以独立解析的数据。

第 95–96 行缩进已退回，等所有对话跑完再打印并保存汇总。工作区已有的 [context_dev.json](results/context_dev.json) 里，`turns` 和 `strict` 都是 3385，所以 [context_dev.jsonl](results/context_dev.jsonl) 为空。这里的 3385 是轮数，1500 是对话数。

<a id="part6"></a>

## 六、experiment() 如何比较三种模式

### 第 99–103 行　准备模型、目录和长度限制

```python
def experiment(args):
    from context_model import Verifier
    from native import server
    dest = args.out or OUT / str(args.seed) / 'context_v2'
    limits = budgets(args.config)
```

`args` 保存命令行参数。第 100–101 行在函数内部导入 [Verifier](context_model.py#L7) 和 [server](native.py#L7)。只有进入实验函数，才会执行这里的导入。真正启动模型服务要到第 115 行。

第 102 行的 `or` 会优先返回左边用户指定的输出路径。如果没有 `--out`，就组合默认目录。默认种子下得到 `prefix_lab/results/314159/context_v2`。

第 103 行加载每个角色的限制。以当前温控配置为例，`history_turns=1` 允许按角色筛选时回看上一轮，`history_tokens=96` 限制可选历史摘要，`prompt_tokens=1024` 限制包含指令、系统说明、依赖、历史和模板的完整模型输入。`shared` 采用自己的历史范围和 768 token 的摘要上限，完整输入仍受角色总上限限制。

### 第 104–109 行　选择小规模试跑或完整实验

```python
    if args.pilot:
        ids = split()[0][:20]
        corpus = groups()
        cases = [corpus[k][i % 5] for i, k in enumerate(ids)]
    else:
        cases = sample(args.seed)
```

`--pilot` 会走上面的分支。`[:20]` 从开头取到下标 20 之前，即前 20 个开发任务。`enumerate(ids)` 同时给出序号 `i` 和任务编号 `k`。`%` 取除法的余数，因此 `i % 5` 按 `0、1、2、3、4、0、1……` 循环。

第 107 行等价于下面的写法。

```python
cases = []
for i, k in enumerate(ids):
    variants = corpus[k]
    case = variants[i % 5]
    cases.append(case)
```

每个任务只取一种说法，共 20 段。完整实验调用 [sample()](data.py#L58)，从 700 个候选任务中不重复地抽 500 个任务，每个任务再随机选一个变体。开发与候选的划分由 `data.py` 的固定种子决定。`args.seed` 控制完整实验的抽样和后面模式的顺序，试跑选哪 20 段由第 105–107 行决定。

### 第 110–114 行　创建新目录，准备随机顺序和计时

```python
    router, city = SkillRouter(), City.load()
    dest.mkdir(exist_ok=False, parents=True)
    rng = random.Random(args.seed)
    order = ['shared', 'scoped', 'rules']
    start = time.perf_counter()
```

第 110 行把路由器和城市数据放在循环外复用。第 111 行 `parents=True` 允许顺便创建缺少的上级目录，`exist_ok=False` 要求最后一级目录是新的，已存在就报 `FileExistsError`。这可以防止误覆盖同一路径的旧实验。

第 112 行创建带种子的随机数生成器。同一个初始种子和相同的调用过程，可以重现打乱的顺序。第 113 行是可打乱的模式列表。第 114 行开始计时，第 129 行用它显示从这里开始的累计用时，包括启动服务的时间。

### 第 115–119 行　启动本地服务，打开压缩文件，保存配置

```python
    with server(dest, slots=2) as api, gzip.open(dest / 'traces.jsonl.gz', 'wt', encoding='utf8', compresslevel=2) as f:
        template = api.template('SYSTEM_BLOCK', 'USER_BLOCK')
        write(dest / 'config.json', dict(seed=args.seed, pilot=args.pilot, slots=2, template=template,
                                         budgets={k: vars(v) for k, v in limits.items()},
                                         ids=[case['case_id'] for case in cases]))
```

第 115 行在一个 `with` 里管理两个资源。

1. `server(dest, slots=2) as api` 启动一个本地模型服务，得到可以向它发请求的 `api`。两个槽位可以分别保存模型处理过的上下文缓存。六个逻辑角色会轮流使用它们。
2. `gzip.open(...) as f` 打开压缩文件。`'wt'` 表示写入文本，`compresslevel=2` 指定压缩等级。退出 `with` 时文件关闭，本地服务也会结束。

第 116 行向服务获取模型使用的对话格式。`SYSTEM_BLOCK` 和 `USER_BLOCK` 是占位文字，后面由 [Context.render()](agent_context.py#L142) 换成真正的系统说明和用户内容。

第 117–119 行把种子、是否试跑、槽位数、模板、各角色预算和本次案例编号写进 `config.json`。`vars(v)` 把预算对象的属性拿出来组成字典，方便写入 JSON。

### 第 120–126 行　同一段对话各跑三遍

```python
        for i, case in enumerate(cases):
            rng.shuffle(order)
            for mode in order:
                verifier = None if mode == 'rules' else Verifier(api, template, 2)
                result = simulate(city, case, router, limits, mode, verifier)
                result['requests'] = verifier.requests if verifier else []
                f.write(dump(result) + '\n')
```

- 第 120 行是外层循环，一次拿出一段对话。`i` 从 0 开始。
- 第 121 行 `rng.shuffle(order)` 直接修改列表顺序。这样不必让某一种模式每次都排第一。每种模式仍会跑一次。
- 第 122 行是内层循环，依次取出当前模式。
- 第 123 行用条件表达式决定是否需要模型。`rules` 得到 `None`。另两种模式新建一个 `Verifier` 实例，它会在开始时清空两个槽位。
- 第 124 行使用相同的 `case` 调用第 27 行。第 28–29 行每次都重新创建模拟车和上下文。
- 第 125 行把模型请求记录附到结果里。没有复核器就用空列表。即便有复核器，一段对话若没有选择题，请求列表也可能为空。
- 第 126 行按“一段对话的一种模式占一行”写入压缩文件。试跑通常写 `20 × 3 = 60` 行，完整实验写 `500 × 3 = 1500` 行。这里每一行本身可以含多轮、多步和多次模型请求。

**为什么第 123 行创建的是对象，第 124 行却可以当函数传进去？** [Verifier.__call__](context_model.py#L15) 让这个对象可以像函数那样被调用。下图显示同一个对象在不同位置用了不同的变量名。

```text
experiment() 里的 verifier
    → simulate() 的第六个参数 decide
        → Actions 对象保存的 self.decide
            → 遇到选择题时 self.decide(ctx, role, question, choices)
                → Verifier.__call__() 组装输入，向本地模型提问
```

**这里和 KV Cache 有什么关系？** `ctx` 保存“哪些文字、哪些事实可以给这个角色看”。KV Cache 是模型计算过一段输入后保留的中间结果，输入开头有可复用的部分时可以少算一些。前者由 [agent_context.py](agent_context.py#L126) 筛选，后者涉及 [context_model.py](context_model.py#L15) 的槽位选择和 [native.py](native.py#L69) 的请求。`context_run.py` 把这些步骤组织在一起。

例如本例第 2 轮，`shared` 的温控模型输入含完整原话和 6 条相关记录，`scoped` 的输入含温控分句和 1 条相关记录。归档中两次输入分别是 329 和 152 个 token，两次 `cache_n` 都是 0。**输入变短和命中缓存可以分别发生。** 这条记录展示的是输入变短，不能据此说省下的 177 个 token 都来自缓存。

### 第 127–131 行　保存进度，然后单独评分

```python
            f.flush()
            if i % 50 == 0 or i + 1 == len(cases):
                print(i+1, round(time.perf_counter() - start, 1), 's', flush=True)
    from context_score import score
    score(dest)
```

第 127 行的缩进比第 126 行少一级，说明同一案例的三种模式都跑完才 `flush()` 一次。它让已经写入的缓冲数据向下层输出。第 129 行的 `flush=True` 让屏幕上的进度及时显示。

第 128 行判断是否到了要打印进度的时候。`i` 从 0 开始，`i % 50 == 0` 在 `0、50、100……` 成立。打印的是 `i + 1`，所以会看到第 1、51、101……段，另外最后一段必打印。`round(..., 1)` 将运行秒数保留到一位小数。

第 130–131 行又少一级缩进，此时已退出 `with`。程序再调用 [score(dest)](context_score.py#L55)，读回刚才的记录，并在内部调用本文件的 `evaluate` 评分。开发检查是“做一段、评一段”，这里是“先做完并保存，再统一评”。

| 完整实验的文件 | 想看什么时打开它 |
|---|---|
| [config.json](results/314159/context_v2/config.json) | 用的是哪些案例、种子和配置 |
| `traces.jsonl.gz` | 每一轮的调用参数、回执、模型输入和回答。压缩文件，也可以用项目的 [对照页](context_compare.html) 看示例 |
| [checks.jsonl](results/314159/context_v2/checks.jsonl) | 每段、每轮的评分 |
| [scores.json](results/314159/context_v2/scores.json) | 各模式的通过数、耗时、输入和缓存等汇总 |
| [server.log](results/314159/context_v2/server.log) | 本地模型服务的启动和运行日志 |

<a id="part7"></a>

## 七、从文件最后几行看程序怎么启动

### 第 134–143 行　读取命令行参数

```python
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, default=314159)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
```

`if __name__ == '__main__':` 表示“直接运行这个文件时，才执行下面这一段”。别的文件写 `from context_run import evaluate` 时，可以使用评分函数，导入过程不会自动开始三组实验。

第 135 行创建参数解析器，用第 1 行的文档字符串作为帮助说明。`add_argument` 每次声明一个参数。`type=Path` 把输入转成路径对象，`type=int` 把种子转成整数。没传 `--config` 时使用默认配置，没传 `--out` 时得到 `None`，没传 `--seed` 时使用 `314159`。

第 139 行创建互斥组。`action='store_true'` 的意思是命令里写了这个开关就得到 `True`，没写就得到 `False`。`--dev`、`--smoke`、`--pilot` 最多选一个，也可以一个都不写。第 143 行正式解析，把结果放在 `args` 对象里。

### 第 144–149 行　决定先调用哪个函数

```python
    if args.smoke:
        smoke()
    elif args.dev:
        devcheck()
    else:
        experiment(args)
```

| 运行时的选项 | 实际走过的函数 | 是否会启动本地模型服务 |
|---|---|---|
| `--smoke` | `smoke()`，读一次空调 | 否 |
| `--dev` | `devcheck() → simulate() → evaluate()`，检查全部开发变体 | 否 |
| `--pilot` | `experiment(args)`，第 104 行选择 20 段，三种模式都跑 | 是 |
| 上面三个开关都省略 | `experiment(args)`，第 109 行抽取 500 段，三种模式都跑 | 是 |

**为什么最后没有单写 `elif args.pilot`？** 小规模试跑和完整实验只在选数据时不同。它们都进入最后的 `else`，等到第 104 行再分开。

### 在当前电脑上先看帮助

在工作区根目录打开 PowerShell，下面两行会显示支持的参数，不启动实验，也不改写结果。第一行保存项目用的 Python 路径，第二行用 `&` 调用它。`-X utf8` 使用 UTF-8，`-B` 避免写出 Python 字节码缓存。

```powershell
$py = "$HOME/Desktop/car-bench-main/.venv/Scripts/python.exe"
& $py -X utf8 -B prefix_lab/context_run.py --help
```

运行前留意文件去向。`--smoke` 会改写 `results/context_smoke.json`，`--dev` 会改写 `results/context_dev.json` 和 `results/context_dev.jsonl`。这两个分支不使用 `--out`、`--seed` 或自定义 `--config`。项目已有默认实验目录，`--pilot` 或完整实验要用 `--out` 指向尚不存在的新目录。具体环境见 [CONTEXT.md](CONTEXT.md)。

## 最后，用三个问题检查自己是否读懂了

1. **某轮开始前有 4 步，结束时共有 6 步，本轮保存哪些？** 下标 4 和 5。第 42 行记下 4，第 53 行从 4 取到末尾。
2. **模型选错了，模拟车一定会跟着做错吗？** 这套程序会比对规则和模型的选择。冲突时停止当前轮，冲突的设置没有发出，已成功的动作会保留。看第 47–50 行和 [Actions.pick()](cockpit_actions.py#L63)。
3. **最后车况符合要求，就一定严格通过吗？** 还要检查是否记录了错误、已调用工具是否都成功、工具与参数的先后次序是否完全一致。开头漏掉自动循环那一步的例子，就能说明第 72–73 行为什么要一项项检查。

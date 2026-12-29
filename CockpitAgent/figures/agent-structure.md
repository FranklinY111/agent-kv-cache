# 座舱 Agent 结构

路由 Agent 选卡，领域 Agent 持有操作规则，执行器根据真实回执推进。每个 Agent 身份都对应同一模型上的一次推理请求。取消和已识别的能力缺失由主循环直接答复。 [TRACE](https://arxiv.org/html/2608.22793v2)

```mermaid
---
config:
  theme: base
  htmlLabels: false
  themeVariables:
    fontFamily: 'Microsoft YaHei, Segoe UI, sans-serif'
    fontSize: '17px'
    lineColor: '#475569'
    edgeLabelBackground: '#FFFFFF'
  flowchart:
    curve: basis
    nodeSpacing: 25
    rankSpacing: 32
    wrappingWidth: 310
    subGraphTitleMargin: {top: 8, bottom: 12}
---
flowchart TB
    user([用户原话与最近对话])
    router["路由 Agent · Qwen3<br/>规则生成候选，模型选 1–2 张卡<br/>候选不足时查全量索引"]
    bank["TRACE 技能库 · 26 张卡<br/>短描述 · 正文 · 工具范围"]
    dispatch{"按所选技能分派"}

    subgraph agents["动作 Agent · 共用 Qwen3-1.7B"]
        direction LR
        domains["领域 Agent<br/>温控与车窗 · 电量与续航<br/>地点与导航 · 媒体 · 联系人"]
        coordination["协调 Agent<br/>跨领域多目标<br/>电量条件联动"]
        general["通用 Agent<br/>空选卡或通用请求"]
    end

    plan["共享动作规划器<br/>读取技能正文和工具范围<br/>根据证据与权限生成菜单<br/>用受限语法签发动作"]
    tools["执行模拟工具<br/>校验参数与条件，返回回执"]
    result([答复 · 追问 · 说明限制])

    user --> router --> dispatch
    bank -. 短描述 .-> router
    dispatch -->|单一领域| domains
    dispatch -->|跨域或电量条件| coordination
    dispatch -->|通用| general
    domains --> plan
    coordination --> plan
    general --> plan
    plan -->|工具签名| tools
    plan -->|追问或结束| result
    plan -. 可重选一次 .-> router
    tools -->|执行已完成| result
    tools -. 继续时带回本轮回执 .-> plan

    classDef io fill:#E7F6EF,stroke:#2D7461,color:#113B32,stroke-width:1.5px
    classDef routing fill:#EAF1FF,stroke:#4268A7,color:#18335A,stroke-width:1.5px
    classDef role fill:#EFF0FF,stroke:#6B63A6,color:#332B63,stroke-width:1.5px
    classDef skill fill:#FFF4DE,stroke:#976615,color:#553908,stroke-width:1.5px
    classDef execution fill:#EAF5FD,stroke:#397496,color:#164057,stroke-width:1.5px
    class user,result io
    class router,dispatch routing
    class domains,coordination,general role
    class bank skill
    class plan,tools execution
    style agents fill:#F8F8FD,stroke:#B1A9CF,color:#332B63
```

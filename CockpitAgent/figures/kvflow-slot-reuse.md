# 现有原型的 KVFlow 式前缀复用

运行时使用候选和当前阶段估计下次调用步数。受控重放预先给定导航 → 路由 → 车内环境 → 导航。当车内环境要进槽时，按步数策略保留下一步要用的导航槽，淘汰路由槽。LRU 在相同位置挤掉导航。论文还使用 radix 节点管理和异步预取。 [KVFlow §3](https://arxiv.org/html/2507.07400v1#S3)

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
    rankSpacing: 34
    wrappingWidth: 310
---
flowchart TB
    static_part["静态前缀<br/>公共规则 → 领域职责 → 技能卡正文"]
    private["私有后缀<br/>原话、历史、回执、动态菜单"]

    steps["Agent ID + 预计执行步数<br/>路由阶段的候选领域距当前一步<br/>动作阶段本域零步，路由一步"]
    choose["选槽顺序<br/>同角色 → 空槽 → 淘汰<br/>先淘汰预计最晚执行的角色<br/>步数相同用 LRU"]
    match["匹配连续 token 前缀<br/>跨会话命中限于静态交集<br/>需要时先截断驻留提示"]
    storage["llama.cpp · 两个 1,024 token 槽<br/>每槽驻留一个角色最近的提示<br/>Qwen3 继续预填充并生成"]

    static_part -->|后接| private --> match
    steps --> choose --> match --> storage

    classDef stable fill:#EAF1FF,stroke:#4268A7,color:#18335A,stroke-width:1.5px
    classDef dynamic fill:#FEF1DF,stroke:#976615,color:#553908,stroke-width:1.5px
    classDef control fill:#EFF0FF,stroke:#6B63A6,color:#332B63,stroke-width:1.5px
    classDef engine fill:#E7F6EF,stroke:#2D7461,color:#113B32,stroke-width:1.5px
    class static_part stable
    class private dynamic
    class steps,choose control
    class match,storage engine
```

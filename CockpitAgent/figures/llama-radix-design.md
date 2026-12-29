# llama.cpp 上的 radix KV 接入设计

Radix 树在调度器保存 token 边、前缀深度和锚序列 ID，llama.cpp 的统一 KV 池持有实际 KV。公共规则分叉到不同角色，同角色继续按技能正文分叉。树只登记已成功预填充的静态 token。 [llama.cpp 的同流序列共享](https://raw.githubusercontent.com/ggml-org/llama.cpp/5aeac37a3/src/llama-kv-cache.cpp)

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
    nodeSpacing: 24
    rankSpacing: 32
    wrappingWidth: 300
    subGraphTitleMargin: {top: 8, bottom: 12}
---
flowchart TB
    request([Agent 请求<br/>token IDs、静态边界、未来执行步数])

    subgraph scheduler["C++ 调度层"]
        direction TB
        lookup["Radix 树 · 边存 token 片段<br/>查找已缓存的最长静态前缀<br/>返回长度 L 和锚序列"]
        register["登记新静态前缀<br/>分裂边，为新分支保留锚序列"]
        evict["淘汰空闲叶<br/>共享路径取 Agent 的最小步数<br/>先淘汰步数最大者，同分用 LRU<br/>用 seq_rm 释放被淘汰的锚序列"]
    end

    subgraph native["llama.cpp · unified KV"]
        direction TB
        fork["seq_cp 共享前缀 KV<br/>让请求序列引用位置 [0, L)"]
        suffix["llama_decode 计算后缀<br/>从位置 L 继续，随后生成"]
        release["seq_rm 解除序列引用<br/>最后一个引用消失时归还 cell"]
    end

    request --> lookup --> fork --> suffix
    suffix -->|静态片段计算成功| register
    register -. 更新前缀索引 .-> lookup
    lookup -. 空间不足 .-> evict
    suffix -->|请求结束时释放请求序列| release

    classDef input fill:#EAF1FF,stroke:#4268A7,color:#18335A,stroke-width:1.5px
    classDef control fill:#EFF0FF,stroke:#6B63A6,color:#332B63,stroke-width:1.5px
    classDef engine fill:#E7F6EF,stroke:#2D7461,color:#113B32,stroke-width:1.5px
    class request input
    class lookup,register,evict control
    class fork,suffix,release engine
    style scheduler fill:#F8F8FD,stroke:#B1A9CF,color:#332B63
    style native fill:#F7FCF9,stroke:#A7C6BC,color:#113B32
```

## 接到现有座舱流程

1. 继续用 `AgentStep` 传递角色和步数。把实际 token ID、静态前缀长度和这份元数据传给链接 `libllama` 的 C++ 调度器，或接入 `llama-server` 的 `server-context.cpp`。用同一 `llama_context` 和 `kv_unified=true`，给活跃请求和树中的锚序列分配不同的 `seq_id`。 [当前服务端的槽内前缀匹配](https://raw.githubusercontent.com/ggml-org/llama.cpp/5aeac37a3/tools/server/server-context.cpp)
2. 树的压缩边保存连续 token ID。节点保存到根的深度、持有这段 KV 的锚序列 ID、子边和最近访问时间。查找在静态边界截止。两个提示共享边的一部分时，把边从分叉处切开，确保公共节点自己的锚序列能独立保留前缀。
3. 命中长度为 `L` 时，从锚序列向空的请求序列执行 `llama_memory_seq_cp(mem, anchor, request, 0, L)`。给 `llama_decode` 提交后缀 token，位置从 `L` 连续递增。若整个输入都命中且需要首步 logits，留最后一个 prompt token 给 `llama_decode`。 [llama.cpp 序列内存 API](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/include/llama.h)
4. 计算成功后，将新分支的静态段挂到自己的锚序列。释放请求时清掉其 `seq_id`。压力下淘汰空闲叶并移除对应锚序列，其他序列继续引用共享前缀。用边的有效 token 数量和空闲序列 ID 一起管理容量。 [统一 KV 的引用更新](https://raw.githubusercontent.com/ggml-org/llama.cpp/5aeac37a3/src/llama-kv-cache.cpp)

## 本机原语验证

本机 b11719 的官方 `llama-batched-bench` 使用 Qwen3-1.7B-Q4_K_M，一次处理两条序列，各接 16 token 的生成段。用 `--kv-unified -pps` 共享 256 个前缀 token 时，基准口径的 `N_KV` 为 `256 + 2 × 16 = 288`。分流模式即使复用预填充，仍需 `2 × (256 + 16) = 544` 个位置。这项测试验证统一池的共享机制，图中的 radix 管理属于接入设计。 [本机输出](../implement-stage/llama-prefix-primitive.json) · [基准源码](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/batched-bench/batched-bench.cpp)

"""Report labels and quantitative tables read from saved evidence."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"/"integrated"
ANALYSIS=RESULTS/"analysis"
LABELS={
"full":"全工具 · 追加","fullcold":"全工具 · 全冷","fullstatic":"全工具 · 只留目录",
"hint":"全工具 · 软提示","fullhard":"全工具 · 模式门控","partition":"旧六组","scoped":"SCOPED",
"top3":"动态 Top-3","prototype":"双塔原型","direct":"双塔原型 · 直接计算","conformal":"保形候选",
"compact":"紧凑组","expanded":"低置信扩域","balanced":"均衡组 · 四分支",
"flat":"同组 · 共享工具后置","single":"同组 · 单槽追加","static":"同组 · 只留目录",
"cold":"同组 · 全冷","mask":"全目录 · 当步掩码","late":"每步尾置工具","window":"2K 软窗口",
"anchors":"旧轮类型化摘录","checkpoint":"分批压缩","hard":"均衡组 · 模式门控",
"ledger":"首次追加 · 当步限权","ledgerhard":"首次追加 · 模式门控","union":"首次追加 · 累计权限",
"ledger3":"Top-3 首次追加","ledgerwide":"扩域首次追加","ledgerquiet":"首次追加 · 无名单",
"ledgeronce":"首次追加 · 原回执一次可见","ledgerturn":"首次追加 · 轮内暂存",
"ledgercheck":"首次追加 · 分批压缩","fullonce":"全工具 · 原回执一次可见","fullturn":"全工具 · 轮内暂存",
"generated":"生成函数名选组","generated3":"生成三个候选","lexical":"文本头选组","lexical3":"文本头 Top-3",
"hidden":"纯隐状态选组","fusion":"融合头选组","fusion3":"融合头 Top-3","nofocus":"均衡组 · 无提示",
"policy":"均衡组 · 规则节选","sharedfull":"同槽 · 全文限权","sharedall":"同槽 · 全文全选",
"sharedsig":"同槽 · 签名限权","sharedsigall":"同槽 · 签名全选","sharedsignone":"签名 · 无路由",
"sharedreg":"同槽 · 首次追加","sharedreg3":"同槽 · Top-3 追加","sharedregpure":"同槽 · 纯隐状态追加",
"sharedreghard":"同槽 · 追加模式门控","sharedsighard":"同槽 · 签名模式门控",
"unionhard":"累计权限 · 模式门控","widehard":"扩域 · 模式门控","hardonce":"模式门控 · 回执一次可见",
"ledger3hard":"Top-3 追加 · 模式门控","ledgerwidehard":"扩域追加 · 模式门控",
}
DOMAINS={"both":"两域合计","retail":"零售","airline":"航空"}

def label(k):
    tag,_,suffix=k.partition("+")
    return LABELS.get(tag,tag)+{"guard":" + 记忆及审批","memory":" + 记忆","approval":" + 审批","":""}.get(suffix,"")

def read(p):return json.loads(Path(p).read_bytes())
def fmt(s,n=1,unit=""):
    if isinstance(s,dict):s=s.get("value")
    if s is None:return "—"
    return f"{s:,.{n}f}"+unit

def ci(s,n=2):
    if not s:return "—"
    return f"{fmt(s,n)} [{fmt(s['lo'],n)}, {fmt(s['hi'],n)}]"

def offline(phase,d="both"):return read(ANALYSIS/f"offline_{phase}_{d}.json")
def save(name,lines):(HERE/name).write_text("\n".join(lines).rstrip()+"\n",encoding="utf8")

def bars(a,methods):
    out=["| 方法 | 可调数 | 覆盖率 % | 新目录 | 新历史 | 暂存 | 执行器新增 | 含探针新增 | 历史复用 % |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in methods:
        if k not in a['arms']:continue
        m=a["arms"][k]["metrics"]
        def z(field):return fmt(m.get(field),2 if field in ("coverage","width") else 1)
        out.append("| "+label(k)+" | "+" | ".join(z(j) for j in ["width","coverage","fresh_static","fresh_history",
                         "temporary","fresh","whole","history_reuse"])+" |")
    return out+[""]

def offline_text():
    allsteps=offline("all")
    calls=offline("calls")
    m=allsteps["mode"]
    out=["# τ-bench 前缀复用与历史更新 · 全量历史回放","",
         "本文把候选覆盖、执行器新增 token、路由开销分开。数字来自历史轨迹和 Qwen 分词器，不能据此推断 GPU 墙钟或闭环任务成功率。","",
         "**换组会打断旧对话。** 保留四个子 Agent 分支能改善组间返回，但旧对话在某个新组首次出现时仍需重算。在同一会话中只追加首次激活的工具定义，可以让后续请求沿用已经提交的历史。","",
         "## 1　测量边界","",
         "- [原版 τ-bench](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) 的 115 个零售、50 个航空任务，各含 4 次 GPT-4o 和 8 次 Sonnet 历史，共 1,980 条。87 个域内用户簇按五折隔离。模型使用同一基准中其他用户的监督，属于域内交叉拟合。训练结果不能证明跨域零样本泛化。",
         "- 每次选组只读当时已有的消息。全步回放处理 26,316 个助手决策，包括 12,031 次回复。已知调用回放只在 14,285 个原调用位置进入执行器。前者是主要历史成本指标，后者用于对接旧实验。每一条轨迹都从空缓存开始。",
         "- 执行器有 16,384 个位置，预留 320 个生成位置和 32 个余量。共享历史上限 11,680，超长时仅删除完整事件。2K 窗口也保留首个请求和最新完整事务，必要时超过软上限。分支复用按真实 token ID 的最长公共前缀计算。多个物理槽共用固定容量。",
         "- 执行器新增量等于新目录、新历史、暂存后缀之和。新历史包括第一次读取的消息和不得不重读的历史。尾置工具计入暂存。含探针新增还加上独立路由上下文的实际分词增量，均摊在本表执行器请求数上，包含推进回复步的成本。两条流的单位耗时可能不同。",
         "- 区间按域内用户整簇配对重采样 5,000 次，种子 42。保留同一用户的全部轨迹与决策，固定已经训练的模型。百分比节省用 100 × (1 − 新值 / 对照值)，负值表示增加。","",
         "## 2　全部助手决策",""]
    order=("full","fullhard","scoped","prototype","top3","expanded","balanced","hard","static","single",
           "mask","late","window","anchors","checkpoint","ledger","ledgerhard","ledgerquiet","union",
           "ledger3","ledgerwide","ledgeronce","ledgerturn","ledgercheck","fullonce","fullturn")
    out+=bars(allsteps,order)
    out+=["全工具基础版没有额外模式探针。覆盖率只检查参考工具是否在候选集合。回复位置没有目标工具。硬门控的候选覆盖不等于成功转交给工具。","",
          "### 两域分别核对","",
          "| 方法 | 零售新增 | 航空新增 | 零售含探针 | 航空含探针 | 零售覆盖 % | 航空覆盖 % |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    ds=[offline("all",d) for d in ("retail","airline")]
    for k in ("full","balanced","static","single","anchors","ledger","ledgerquiet","ledgerhard","ledgeronce","union"):
        vals=[fmt(z["arms"][k]["metrics"][metric],2 if metric=="coverage" else 1) for metric in ("fresh","whole","coverage") for z in ds]
        out.append("| "+label(k)+" | "+" | ".join(vals)+" |")
    out+=["","### 误差来自哪一步","",
          f"在 {m['gold_calls']:,} 个参考调用中，模式头漏掉 {m['fn']:,} 个，放行 {m['tp']:,} 个。已放行的调用里，均衡组又漏掉 {m['missed_group_after_dispatch']:,} 个，剩下 {m['tp']-m['missed_group_after_dispatch']:,} 个进入正确候选集合。另有 {m['fp']:,} 次参考回复被判为调用。该级联分解对应模式阈值 0.5 和每步更新的均衡菜单。闭环中的软提示允许下层独立决定是否调用，硬门控在回复时沿用上一目录。","",
          "## 3　只看已知需要调用的步骤",""]
    out+=bars(calls,("fullcold","fullstatic","full","partition","scoped","top3","conformal","prototype",
                 "compact","expanded","flat","balanced","cold","static","single","mask","late","window","anchors","checkpoint",
                 "ledger","ledgeronce","ledgerturn","ledger3","ledgerwide","union"))
    out+=["旧协议核算采用项目原始目录模板。旧六组、SCOPED、平铺、紧凑、均衡、扩域两域的覆盖次数、组宽总数、切换次数和静态重算 token 均与上轮相符。新模板保留整篇政策，加上执行指令和真实历史，因此新表中目录 token 不应与旧模板混算。航空的原始保形候选在当前设置下退回全目录，不能单看候选覆盖率。","",
          "## 4　配对差值","",
          "| 调度 | 新方法相对对照 | 执行器新增节省 % [95% 区间] | 含探针新增节省 % [95% 区间] |",
          "|---|---|---:|---:|"]
    for phase,data in (("全部",allsteps),("调用",calls)):
        for new,old in (("balanced","flat"),("balanced","single"),("balanced","static"),("balanced","full"),
                        ("ledger","balanced"),("ledger","full"),("ledgeronce","ledger"),("ledgerturn","ledger"),
                        ("ledger3","top3"),("ledgerwide","expanded")):
            q=data["pairs"].get(new+"__"+old)
            if q:
                out.append(f"| {phase} | {label(new)} 相对 {label(old)} | {ci(q['fresh_saving_pct'])} | {ci(q['whole_saving_pct'])} |")
    out+=["","## 5　哪一部分具有可复用性","",
          "设上一请求留下的已提交前缀为 P，当前新消息为 ΔH，首次激活的工具集合为 D。首次追加方法把本步输入组织为 P + ΔH + 原文定义(D) + 临时可调名单和提示。当预算足够且历史未被重写时，模型读完后仅保留临时后缀之前的内容。下一请求从该保留内容开始，前缀始终精确匹配。对每次增长求和，整条轨迹对每个被激活工具至多装入一次定义，另加每批的包装符。受限窗口重建时该结论对每个连续区段成立。",
          "",
          "可见文本和调用权限分别维护。旧工具定义仍可被模型看到，当步可调用集合由解码语法约束。累计权限版本允许调用所有已出现工具，因此可能多覆盖目标，也扩大了干扰面。独立探针、名单提示、首次加载、采样长度及历史变长带来的注意力成本都不会因这个界消失。","",
          "### 可借鉴的工作","",
          "- [AOrchestra](https://proceedings.mlr.press/v306/ruan26e.html) 用任务、上下文、工具与模型构成动态执行器。本地生成式委派只抽取其选组机制，保持基座一致。",
          "- [Residency Is Not Enough](https://arxiv.org/abs/2612.11419) 区分历史改写和缓存逐出。这里的单槽与分支对照测量留驻，首次追加和批量改写对照测量历史组织。",
          "- [Don't Break the Cache](https://arxiv.org/abs/2601.06007) 研究动态内容布局。[CacheRouter](https://arxiv.org/abs/2608.22708) 将长尾工具发现交给另一条路径。全目录加掩码和尾置工具是本地机制对照。",
          "- [Anthropic Tool Search](https://www.anthropic.com/engineering/advanced-tool-use) 与 [OpenAI Tool Search](https://developers.openai.com/api/docs/guides/tools-tool-search) 都为延迟载入提供实现先例。新增定义本身不宜宣称首创。这里考察学得的功能组、当前权限和物理连续前缀的配合。","",
          "### 可复核材料","",
          "[分臂数据与区间](results/integrated/analysis/offline.csv) · [预先指定的比较](results/integrated/MATRIX.md) · [事后探索](results/integrated/EXPLORATORY.md) · [基础回放](integrated_replay.py) · [首次追加实现](integrated_ledger.py) · [统计](integrated_offline_stats.py)"]
    save("INTEGRATED_OFFLINE.md",out)

if __name__=="__main__":offline_text()

"""双塔隐空间功能内聚与前缀复用协同的子智能体构造与路由模块。

核心目标：
在已有双塔隐空间路由与工具选取（latent_train / latent_sets）的基础上，自动构造一组
兼具【高功能语义内聚】与【高物理 KV 前缀复用】的子智能体（Subagent）层级前缀树，
并与双塔隐空间原生闭环对接（支持原型键直连路由、缓存感知零切换复用与保形安全扩域）。

三阶段协同算法：
1. 阶段 1（功能内聚核心构造）：利用双塔文档塔工具键 K 与去偏规则条款归属 A 构成隐空间
   功能亲和核，通过模块度式精确集合划分 MILP（N<=20）或隐空间约束凝聚（N>20）构造
   互斥、职责清晰、写操作严格隔离的 Subagent 核心，自动确定 Subagent 数量。
2. 阶段 2（共享只读前缀提升与前缀树编译）：在绝不复制任何写工具的前提下，按相关性准入
   将高频只读查询工具提升为多叶共享前缀脊柱，并用精确子集动态规划（m<=12）或加权层次
   凝聚求最优层级前缀树与 BPE 无漂移物理排序。
3. 阶段 3（双塔原生 Subagent 路由）：为每个 Subagent 编译 96 维隐空间原型键 e_a，
   支持零查表开放集原型路由、独立校准折选定的缓存感知零切换复用路由，以及高熵保形扩域。
"""
import argparse
from dataclasses import dataclass, asdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.special import softmax
import torch
import torch.nn.functional as F

# 兼容本地虚拟环境中的 tokenizers 依赖
try:
    import tokenizers  # noqa: F401
except ModuleNotFoundError:
    _venv_site = Path.home() / "Desktop/car-bench-main/.venv/Lib/site-packages"
    if (_venv_site / "tokenizers").exists():
        sys.path.append(str(_venv_site))

from latent_train import load_docs, load_probe, ROOT, DOMAINS
from latent_policy import Compiler, load as load_policy_pack, normalize
from latent_sets import probabilities as conformal_probs, required as conformal_required
from orchestrate_data import read, write
from orchestrate_transfer import bootstrap
from partition_tau import INPUT, inventory, catalog, tokenizer

OUT = ROOT / "subagent"


@dataclass(frozen=True)
class ConstructConfig:
    """子智能体构造配置参数（分阶段解耦，便于消融与帕累托调节）。"""
    # 阶段 1：功能内聚核心构造超参
    pol_weight: float = 0.35          # 去偏规则条款相似度在功能亲和核中的占比
    max_core_tools: int = 4           # 单个功能核心最多包含的专属工具数
    tau_centroid: float = 0.45        # 核心内每个成员到质心的最小功能余弦底线
    tau_pair: float = 0.22            # 模块度功能内聚中性阈值（高于奖励合并，低于惩罚）
    min_pair_sim: float = -0.15       # 核心内禁止出现极端语义对立工具对的硬阈值
    lam_coh: float = 220.0            # 功能内聚模块度权重
    lam_conf: float = 640.0           # 跨核双塔折外混淆惩罚权重
    lam_rw: float = 200.0             # 核心阶段读写混装惩罚（鼓励通用读工具留给阶段2共享）
    lam_w: float = 12.0               # 核心宽度正则权重
    gamma_core: float = 35.0          # 核心数量的稀疏惩罚（控制 Subagent 粒度）
    sw_fee: float = 256.0             # 单次切槽的等价 token 惩罚

    # 阶段 2：共享只读前缀提升与前缀树编译超参
    allow_read_lift: bool = True      # 是否启用共享只读前缀脊柱提升
    max_visible_tools: int = 6        # 单个 Subagent 最大可见工具数（含共享只读工具）
    max_extra_read_tokens: int = 350  # 单个 Subagent 额外挂载只读工具的最大 token 预算
    budget: int = 2560                # 单个 Subagent 静态提示词 token 总预算
    min_flow_rel: float = 0.002       # 只读工具挂载到功能核的最低流程/依赖/亲和相关性门槛
    lift_w_sw: float = 64.0           # 阶段 2 提升目标中的切槽权重
    lift_w_miss: float = 480.0        # 阶段 2 提升目标中的漏覆盖权重
    lift_w_width: float = 18.0        # 阶段 2 提升目标中的平均暴露宽度权重
    max_lift_steps: int = 16          # 贪心前缀提升最大步数
    dp_limit: int = 12                # 前缀树精确子集 DP 的最大连通分量叶数


# 预设两种典型工作档位：均衡档（高内聚+高覆盖+省KV）与紧凑档（极致省KV与窄宽度）
PRESETS = {
    "balanced": ConstructConfig(),
    "compact": ConstructConfig(
        max_core_tools=3,
        gamma_core=18.0,
        max_visible_tools=4,
        max_extra_read_tokens=220,
        lift_w_miss=200.0,
        lift_w_width=28.0,
    ),
    "core_only": ConstructConfig(allow_read_lift=False),
}


def encode_ids(text):
    """使用项目统一的 Qwen 分词器将文本编码为 token ID 列表。"""
    return tokenizer().encode(text, add_special_tokens=False).ids


def lcp_ids(a, b):
    """计算两个 token ID 序列的最长公共前缀（LCP）精确长度。"""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _center_normalize(mat):
    """对二维特征矩阵按列去均值后逐行 L2 归一化，用于消除公共条款背景底噪。"""
    centered = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.where(norms > 1e-8, centered / np.maximum(norms, 1e-8), 0.0)


def extract_latent_space(domain, fold=0, use_trace=True, pol_weight=0.35):
    """提取双塔隐空间中的工具表示、规则条款归属与综合功能相似度矩阵。

    返回值包含：
    - K: 工具在双塔文档塔中的单位键向量 [N, d_k]
    - P: 规则条款在双塔文档塔中的单位键向量 [M, d_k]
    - link: 工具-条款关联概率分布 [N, M]
    - feat: 用于球面质心内聚判定的联合单位特征 [N, d_k + M]
    - sim_key / sim_pol / sim_func: 工具语义、去偏条款、综合功能相似度矩阵 [N, N]
    - pack: 规则与工具元数据包
    """
    t, p, pack = load_docs(domain)
    if domain in DOMAINS:
        net = load_probe(domain, fold)
        with torch.no_grad():
            K_t, P_t = net.keys(t, p)
            K = K_t.numpy().astype(np.float64)
            P = P_t.numpy().astype(np.float64)
            edge_prob = net.edges((K_t, P_t)).softmax(-1).numpy().astype(np.float64)
        if use_trace:
            with np.load(ROOT / domain / f"fold{fold}.npz") as z:
                link = normalize(z["link"])
        else:
            link = edge_prob
        sim_key = K @ K.T
        A_hat = _center_normalize(link)
        sim_pol = A_hat @ A_hat.T
        w_k, w_p = 1.0 - pol_weight, pol_weight
        feat = np.hstack([np.sqrt(w_k) * K, np.sqrt(w_p) * A_hat])
        feat = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        sim_func = feat @ feat.T
        np.fill_diagonal(sim_func, 1.0)
        return dict(K=K, P=P, link=link, feat=feat, sim_key=sim_key, sim_pol=sim_pol,
                    sim_func=sim_func, pack=pack)

    # 座舱 CAR-bench 70 工具域：联合冻结主干工具隐向量、源域迁移投影与规则弱关联
    raw_k = F.normalize(t, dim=1).numpy().astype(np.float64)
    proj_list = []
    for src in DOMAINS:
        for f_idx in range(5):
            net = load_probe(src, f_idx)
            with torch.no_grad():
                k_proj, _ = net.keys(t, p)
            proj_list.append(k_proj.numpy().astype(np.float64))
    K_proj = np.mean(proj_list, axis=0)
    K_proj = K_proj / np.maximum(np.linalg.norm(K_proj, axis=1, keepdims=True), 1e-8)

    # 去均值后的主干原向量能更好分辨车辆不同子系统，避免源域投影把全部 get_* 坍缩在一起
    raw_centered = _center_normalize(raw_k)
    proj_centered = _center_normalize(K_proj)
    K_comb = np.hstack([np.sqrt(0.70) * raw_centered, np.sqrt(0.30) * proj_centered])
    K_comb = K_comb / np.maximum(np.linalg.norm(K_comb, axis=1, keepdims=True), 1e-8)

    # 规则条款关联：结合已保存的跨城双塔迁移边概率与文档公开词法/声明弱标签
    link_path = ROOT / "car" / "link.npy"
    weak = normalize(np.asarray(pack["weak"], dtype=np.float64))
    if link_path.exists():
        trans_link = normalize(np.load(link_path).astype(np.float64))
        link = normalize(0.5 * trans_link + 0.5 * weak)
    else:
        link = weak
    A_hat = _center_normalize(link)
    sim_key = K_comb @ K_comb.T
    sim_pol = A_hat @ A_hat.T

    # 大规模多子系统场景下，去偏规则/技能归属权重更高，用于锚定同一车辆子系统的功能闭环
    w_p = max(pol_weight, 0.65)
    w_k = 1.0 - w_p
    feat = np.hstack([np.sqrt(w_k) * K_comb, np.sqrt(w_p) * A_hat])
    feat = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
    sim_func = feat @ feat.T
    np.fill_diagonal(sim_func, 1.0)
    return dict(K=K_proj, K_semantic=K_comb, P=None, link=link, feat=feat,
                sim_key=sim_key, sim_pol=sim_pol, sim_func=sim_func, pack=pack)


def extract_tau_train_stats(domain, fold, n_tools):
    """严格仅从当前折的 train 用户子集中提取频率、转移、双塔折外混淆与依赖统计。"""
    with np.load(ROOT.parent / "scoped" / domain / "steps.npz") as s:
        y = s["y"]
        ep = s["episode"]
        fold_arr = s["fold"]
        user_arr = s["user"]
        names = s["names"].tolist()
    with np.load(ROOT / domain / f"fold{fold}.npz") as z:
        tr = z["train"]
        cal = z["cal"]
        test = z["test"]
        oof = z["oof_tool"]

    # 严格核验用户隔离，确保训练、校准、测试之间零用户泄漏
    u_tr, u_cal, u_te = set(user_arr[tr].tolist()), set(user_arr[cal].tolist()), set(user_arr[test].tolist())
    if (u_tr & u_cal) or (u_tr & u_te) or (u_cal & u_te):
        raise ValueError(f"检测到用户跨折泄漏: domain={domain}, fold={fold}")

    tr_call = tr[y[tr] >= 0]
    y_tr = y[tr_call]
    ep_tr = ep[tr_call]
    p_oof = softmax(oof[tr_call], axis=1)
    top_oof = p_oof.argmax(axis=1)

    nc = len(y_tr)
    f = np.bincount(y_tr, minlength=n_tools) / max(1, nc)
    valid = ep_tr[1:] == ep_tr[:-1]
    T_true = np.zeros((n_tools, n_tools), dtype=np.float64)
    T_pred = np.zeros((n_tools, n_tools), dtype=np.float64)
    np.add.at(T_true, (y_tr[1:][valid], y_tr[:-1][valid]), 1.0)
    np.add.at(T_pred, (top_oof[1:][valid], top_oof[:-1][valid]), 1.0)
    T = 0.5 * (T_true + T_pred) / max(1, nc)

    # 双塔折外软混淆矩阵 M[真实工具, 预测工具]
    M = np.zeros((n_tools, n_tools), dtype=np.float64)
    np.add.at(M, y_tr, p_oof)
    M /= max(1, nc)

    # 数据依赖边（严格过滤，仅统计 train 折内出现的 episode）
    flow = read(ROOT.parent / "scoped" / "flow" / f"{domain}.json")
    read_tools = set(flow["read_tools"])
    idx_map = {k: i for i, k in enumerate(names)}
    D = np.zeros((n_tools, n_tools), dtype=np.float64)
    tr_eps = set(ep_tr.tolist())
    for row in flow["episodes"]:
        if row["episode"] not in tr_eps:
            continue
        ts = [idx_map[x] for x in row["tools"]]
        for prod_pos, cons_pos in row["dependency"]:
            D[ts[cons_pos], ts[prod_pos]] += 1.0
    D /= max(1, nc)

    return dict(
        f=f, T=T, M=M, D=D,
        y_tr=y_tr, ep_tr=ep_tr, p_oof=p_oof,
        tr_idx=tr, cal_idx=cal, test_idx=test,
        read_tools=read_tools, names=names,
    )


def _zero_trace_prior(sim_func, read_mask, schemas=None, names=None):
    """零样本无轨迹场景下，根据隐空间功能相似度与参数字段交集构造先验转移与依赖矩阵。"""
    n = len(sim_func)
    f = np.full(n, 1.0 / n, dtype=np.float64)
    sim_pos = np.maximum(0.0, sim_func).copy()
    np.fill_diagonal(sim_pos, 0.0)
    row_s = sim_pos.sum(axis=1, keepdims=True)
    P_sim = np.where(row_s > 0, sim_pos / np.maximum(row_s, 1e-8), 0.0)
    T = P_sim * (0.45 / n)
    M = P_sim * (0.25 / n)

    # 利用参数字段重合作为只读生产者 -> 写消费者的轻量结构先验
    D = np.zeros((n, n), dtype=np.float64)
    if schemas is not None and names is not None:
        param_sets = []
        for nm in names:
            fn = schemas[nm]["function"]
            props = set(fn.get("parameters", {}).get("properties", {}).keys())
            words = set(re.findall(r"[a-z]+", (nm + " " + " ".join(props)).lower()))
            param_sets.append(props | words)
        for i in range(n):
            for j in range(n):
                if i != j and read_mask[j]:
                    overlap = len(param_sets[i] & param_sets[j]) / max(1, len(param_sets[i] | param_sets[j]))
                    if overlap > 0.15:
                        D[i, j] = overlap / n
    return dict(f=f, T=T, M=M, D=D)


def compute_read_fanout(read_mask, T, D, sim_func):
    """计算每个只读工具面向不同写工具的有效扇出权重 [0, 1]。

    直觉：
    - 跨多个写业务共享的通用查询（如 get_user_details / get_order_details / get_current_navigation_state）
      有效写扇出高（权重接近 1），应在阶段 1 保持独立，留到阶段 2 提升为多叶共享前缀脊柱；
    - 仅服务于单一垂直子系统的专属查询（如 get_seat_heating_level / get_trunk_door_position）
      有效写扇出低（权重接近 0），应允许在阶段 1 直接与同功能写工具聚合成零切换闭环核心。
    """
    n = len(read_mask)
    writes = [i for i, r in enumerate(read_mask) if not r]
    fanout = np.zeros(n, dtype=np.float64)
    if len(writes) <= 1:
        return fanout
    for r, is_read in enumerate(read_mask):
        if not is_read:
            continue
        # 综合流程转移、数据依赖与隐空间正相似度，度量只读工具 r 服务于各写工具的分布
        w_flow = np.array([T[w, r] + T[r, w] + D[w, r] for w in writes], dtype=np.float64)
        if w_flow.sum() > 1e-8:
            p = w_flow / w_flow.sum()
        else:
            w_sem = np.array([max(0.0, sim_func[w, r]) for w in writes], dtype=np.float64)
            p = w_sem / w_sem.sum() if w_sem.sum() > 1e-8 else np.full(len(writes), 1.0 / len(writes))
        nz = p[p > 1e-12]
        eff_writes = float(np.exp(-np.sum(nz * np.log(nz))))
        # 有效写扇出 <= 1.25 视为子系统专属读工具（权重 0），>= 2.5 视为跨业务通用读工具（权重 1）
        fanout[r] = float(np.clip((eff_writes - 1.25) / 1.25, 0.0, 1.0))
    return fanout


def _core_cost(comb, feat, sim_func, weights, read_mask, fanout, f, T, M, cfg):
    """计算单个候选功能核心的综合构造代价（越小越好）。"""
    k = len(comb)
    idx = list(comb)
    d_c = float(sum(weights[i] for i in idx))
    if k >= 2:
        vecs = feat[idx]
        centroid = vecs.mean(axis=0)
        cnorm = float(np.linalg.norm(centroid))
        if cnorm < 1e-8:
            return None
        cos_to_c = vecs @ (centroid / cnorm)
        if float(cos_to_c.min()) < cfg.tau_centroid:
            return None
        sub = sim_func[np.ix_(idx, idx)]
        if float(sub.min()) < cfg.min_pair_sim:
            return None
        pair_vals = [sub[a, b] for a in range(k) for b in range(a + 1, k)]
        coh_energy = float(np.mean([cfg.tau_pair - v for v in pair_vals])) * (k - 1)
        # 扇出加权读写混装惩罚：仅当高扇出通用只读工具与写工具混装时才施加重罚
        reads_in = [i for i in idx if read_mask[i]]
        writes_in = [i for i in idx if not read_mask[i]]
        if reads_in and writes_in:
            r_frac = len(reads_in) / k
            avg_fan = float(np.mean([fanout[i] for i in reads_in]))
            rw_mix = 4.0 * r_frac * (1.0 - r_frac) * avg_fan * (k - 1)
        else:
            rw_mix = 0.0
    else:
        coh_energy = 0.0
        rw_mix = 0.0

    f_c = float(f[idx].sum())
    in_T = float(T[np.ix_(idx, idx)].sum())
    q_c = max(0.0, f_c - in_T)
    cross_M = float(M[idx].sum() - M[np.ix_(idx, idx)].sum())

    # 尺度无关量纲归一化：使功能内聚项、读写分离项与核心稀疏项在 N=14 与 N=70+ 之间保持一致的相对量级
    scale = 15.0 / max(15.0, float(len(weights)))

    return float(
        q_c * (d_c + cfg.sw_fee)
        + cfg.lam_conf * cross_M
        + cfg.lam_coh * scale * coh_energy
        + cfg.lam_rw * scale * rw_mix
        + cfg.lam_w * f_c * (k - 1)
        + cfg.gamma_core * scale
    )


def solve_functional_cores(feat, sim_func, weights, read_mask, stats=None,
                           trunk=0, cfg=ConstructConfig(), schemas=None, names=None):
    """阶段 1：构造功能高度内聚且互斥的 Subagent 核心集合。

    - 当 N <= 20 时：枚举所有通过内聚底线与预算约束的候选核心，调用 MILP 求全局最优划分并认证下界；
    - 当 N > 20 时（如座舱 70 工具）：使用隐空间约束凝聚 + 局部交换精化求解，保持 O(N^2) 扩展性。
    """
    n = len(weights)
    if stats is None:
        prior = _zero_trace_prior(sim_func, read_mask, schemas, names)
        f, T, M, D = prior["f"], prior["T"], prior["M"], prior["D"]
    else:
        f, T, M, D = stats["f"], stats["T"], stats["M"], stats["D"]
    fanout = compute_read_fanout(read_mask, T, D, sim_func)

    if n <= 20:
        cands, costs = [], []
        for k in range(1, min(cfg.max_core_tools, n) + 1):
            for comb in combinations(range(n), k):
                if trunk + sum(weights[i] for i in comb) > cfg.budget:
                    continue
                val = _core_cost(comb, feat, sim_func, weights, read_mask, fanout, f, T, M, cfg)
                if val is not None:
                    cands.append(comb)
                    costs.append(val)
        m = len(cands)
        A = np.zeros((n, m), dtype=float)
        for col, comb in enumerate(cands):
            for i in comb:
                A[i, col] = 1.0
        res = milp(
            c=np.asarray(costs, dtype=float),
            integrality=np.ones(m),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, np.ones(n), np.ones(n)),
        )
        if not res.success:
            raise RuntimeError(f"阶段 1 集合划分 MILP 求解失败: {res.message}")
        chosen = [cands[j] for j in np.flatnonzero(res.x > 0.5)]
        gap = abs(float(res.fun) - float(res.mip_dual_bound))
        if gap > 1e-4:
            raise RuntimeError(f"MILP 最优性间隙超限: {gap}")
        proof = dict(solver="exact_milp", candidates=m, objective=float(res.fun),
                     dual_bound=float(res.mip_dual_bound), gap=gap)
        return sorted(chosen), proof

    # 大规模工具集（N > 20）：隐空间约束自底向上凝聚 + 局部单元素移动精化
    clusters = [[i] for i in range(n)]
    c_costs = [_core_cost(tuple(c), feat, sim_func, weights, read_mask, fanout, f, T, M, cfg) for c in clusters]
    while True:
        best_gain = 1e-9
        best_merge = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                merged = tuple(sorted(clusters[i] + clusters[j]))
                if len(merged) > cfg.max_core_tools:
                    continue
                if trunk + sum(weights[t] for t in merged) > cfg.budget:
                    continue
                mc = _core_cost(merged, feat, sim_func, weights, read_mask, fanout, f, T, M, cfg)
                if mc is None:
                    continue
                gain = (c_costs[i] + c_costs[j]) - mc
                if gain > best_gain:
                    best_gain = gain
                    best_merge = (i, j, list(merged), mc)
        if best_merge is None:
            break
        i, j, merged, mc = best_merge
        clusters[i] = merged
        c_costs[i] = mc
        clusters.pop(j)
        c_costs.pop(j)

    # 局部单工具迁移精化，保证局部最优
    for _ in range(3):
        moved = False
        for ci in range(len(clusters)):
            if len(clusters[ci]) <= 1:
                continue
            for item in list(clusters[ci]):
                src_after = tuple(x for x in clusters[ci] if x != item)
                src_cost = _core_cost(src_after, feat, sim_func, weights, read_mask, fanout, f, T, M, cfg)
                if src_cost is None:
                    continue
                best_dst = None
                for cj in range(len(clusters)):
                    if cj == ci or len(clusters[cj]) >= cfg.max_core_tools:
                        continue
                    dst_after = tuple(sorted(clusters[cj] + [item]))
                    if trunk + sum(weights[t] for t in dst_after) > cfg.budget:
                        continue
                    dst_cost = _core_cost(dst_after, feat, sim_func, weights, read_mask, fanout, f, T, M, cfg)
                    if dst_cost is None:
                        continue
                    delta = (c_costs[ci] + c_costs[cj]) - (src_cost + dst_cost)
                    if delta > 1e-6 and (best_dst is None or delta > best_dst[0]):
                        best_dst = (delta, cj, list(dst_after), dst_cost)
                if best_dst is not None:
                    _, cj, dst_after, dst_cost = best_dst
                    clusters[ci] = list(src_after)
                    c_costs[ci] = src_cost
                    clusters[cj] = dst_after
                    c_costs[cj] = dst_cost
                    moved = True
                    break
        if not moved:
            break

    chosen = sorted(tuple(sorted(c)) for c in clusters)
    proof = dict(solver="latent_agglomerative", candidates=len(chosen), objective=float(sum(c_costs)))
    return chosen, proof


def _agglomerative_prefix_component(nodes, scopes, block_lens, W_eff):
    """针对大连通分量（m > dp_limit）的加权层次前缀树近似编译。"""
    # 每个簇存储 (叶索引元组, 公共工具集合, 树节点)
    clusters = {
        (u,): (frozenset(scopes[u]), dict(leaf=u, shared=[]))
        for u in nodes
    }
    while len(clusters) > 1:
        keys = sorted(clusters)
        best_score = (-1.0, -1, None, None)
        for i in range(len(keys)):
            a = keys[i]
            sa = clusters[a][0]
            for j in range(i + 1, len(keys)):
                b = keys[j]
                inter = sa & clusters[b][0]
                sh_len = sum(block_lens[t] for t in inter)
                cross = float(sum(W_eff[u, v] for u in a for v in b))
                score = (sh_len * cross, sh_len, a, b)
                if score > best_score:
                    best_score = score
        _, _, a, b = best_score
        sa, na = clusters.pop(a)
        sb, nb = clusters.pop(b)
        merged = tuple(sorted(a + b))
        clusters[merged] = (sa & sb, dict(children=[na, nb], shared=[]))

    # 自顶向下把每个内部节点的所有后代公共块上移，保证公共前缀最长
    _, root = next(iter(clusters.values()))

    def leaves_of(node):
        if "leaf" in node:
            return [node["leaf"]]
        return sum((leaves_of(ch) for ch in node["children"]), [])

    orders = {}

    def emit(node, parent_blocks):
        lvs = leaves_of(node)
        inter = frozenset.intersection(*(frozenset(scopes[u]) for u in lvs))
        add = sorted(inter - set(parent_blocks), key=lambda t: (-block_lens[t], t))
        cur = parent_blocks + add
        if "leaf" in node:
            orders[node["leaf"]] = cur
            return dict(shared=add, leaf=node["leaf"])
        return dict(shared=add, children=[emit(ch, cur) for ch in node["children"]])

    built = emit(root, [])
    return orders, built


def compile_prefix_tree(scopes, block_lens, W_sym, dp_limit=12, block_overlap=None):
    """阶段 2.2：给定各 Subagent 可见集合与切换矩阵，编译最优层级前缀树与块顺序。

    当连通分量叶数 m <= dp_limit 时使用精确子集 DP 求全局最优整块共享；
    随后在叶节点分叉处根据真实分词部分重合（block_overlap）精调首个差异块。
    """
    K = len(scopes)
    W_eff = np.asarray(W_sym, dtype=np.float64) + 1e-4

    # 凡有至少一个公共工具的 Subagent 归入同一连通分量，统一做前缀上移
    adj = {i: set() for i in range(K)}
    for i in range(K):
        si = set(scopes[i])
        for j in range(i + 1, K):
            if si & set(scopes[j]):
                adj[i].add(j)
                adj[j].add(i)

    orders = {}
    forest = []
    pending = set(range(K))
    while pending:
        seed = min(pending)
        comp = {seed}
        fringe = {seed}
        while fringe:
            u = fringe.pop()
            nxt = adj[u] - comp
            comp |= nxt
            fringe |= nxt
        pending -= comp
        nodes = sorted(comp)
        m = len(nodes)
        if m == 1:
            u = nodes[0]
            orders[u] = sorted(scopes[u], key=lambda t: (-block_lens[t], t))
            forest.append(dict(shared=orders[u], leaf=u))
            continue

        if m > dp_limit:
            sub_orders, sub_tree = _agglomerative_prefix_component(nodes, scopes, block_lens, W_eff)
            orders.update(sub_orders)
            forest.append(sub_tree)
            continue

        @lru_cache(None)
        def common(mask):
            sets_in = [frozenset(scopes[nodes[i]]) for i in range(m) if mask & (1 << i)]
            return frozenset.intersection(*sets_in)

        @lru_cache(None)
        def dp(mask):
            if not (mask & (mask - 1)):
                return 0.0, 0
            sh_len = sum(block_lens[t] for t in common(mask))
            best = (-1.0, 0)
            a = (mask - 1) & mask
            while a:
                b = mask ^ a
                if a < b:
                    cross = float(sum(
                        W_eff[nodes[i], nodes[j]]
                        for i in range(m) if a & (1 << i)
                        for j in range(m) if b & (1 << j)
                    ))
                    val = dp(a)[0] + dp(b)[0] + sh_len * cross
                    if val > best[0]:
                        best = (val, a)
                a = (a - 1) & mask
            return best

        def build(mask, parent_blocks):
            c_blocks = sorted(common(mask) - set(parent_blocks), key=lambda t: (-block_lens[t], t))
            cur = parent_blocks + c_blocks
            _, a = dp(mask)
            if a:
                left = build(a, cur)
                right = build(mask ^ a, cur)
                return dict(shared=c_blocks, children=[left, right])
            leaf = nodes[int(mask).bit_length() - 1]
            orders[leaf] = cur
            return dict(shared=c_blocks, leaf=leaf)

        full = (1 << m) - 1
        forest.append(build(full, []))

    # 分叉点 token 级局部精调：若叶节点尾段有多个差异块，把与高频邻居分叉块部分重合最长的放前面
    if block_overlap is not None:
        # 计算每个叶与其他叶的整块公共前缀深度
        for u in range(K):
            ord_u = list(orders[u])
            if len(ord_u) <= 1:
                continue
            # 找到 u 与其最常切换邻居的分叉点
            nbrs = [v for v in range(K) if v != u and W_sym[u, v] > 0]
            if not nbrs:
                continue
            top_v = max(nbrs, key=lambda v: W_sym[u, v])
            ord_v = orders[top_v]
            # 找出两叶的整块公共前缀长度 p
            p = 0
            while p < len(ord_u) and p < len(ord_v) and ord_u[p] == ord_v[p]:
                p += 1
            # 仅对 u 独占且不与任何其他叶共享的纯尾段重排第一个块
            max_shared_depth = 0
            for v in range(K):
                if v == u:
                    continue
                q = 0
                while q < len(ord_u) and q < len(orders[v]) and ord_u[q] == orders[v][q]:
                    q += 1
                if q > max_shared_depth:
                    max_shared_depth = q
            if p == max_shared_depth and p < len(ord_u) - 1 and p < len(ord_v):
                target_blk = ord_v[p]
                tail = ord_u[p:]
                best_blk = max(tail, key=lambda t: block_overlap[t][target_blk])
                tail.remove(best_blk)
                tail.insert(0, best_blk)
                orders[u] = ord_u[:p] + tail

    return orders, forest


def build_block_tokenizer_tables(schemas, policy):
    """预分词所有工具块、根策略与结束符，并强制校验 BPE 拼接无漂移与块前缀唯一性。"""
    cat = catalog(schemas, policy)
    root_text = cat.open + cat.middle
    close_text = cat.close
    root_ids = encode_ids(root_text)
    close_ids = encode_ids(close_text)
    tool_texts = list(cat.tool)
    tool_ids = [encode_ids(s) for s in tool_texts]
    tool_lens = [len(x) for x in tool_ids]

    # 逐块校验与根策略拼接无 BPE 边界合并漂移
    for i, (txt, ids_i) in enumerate(zip(tool_texts, tool_ids)):
        if encode_ids(root_text + txt) != root_ids + ids_i:
            raise ValueError(f"工具块 {cat.names[i]} 与根策略拼接发生分词漂移")
        if encode_ids(txt + close_text) != ids_i + close_ids:
            raise ValueError(f"工具块 {cat.names[i]} 与结束符拼接发生分词漂移")

    # 预计算块间部分 token 重合矩阵（用于分叉点局部精调）
    overlap = [[lcp_ids(a, b) for b in tool_ids] for a in tool_ids]
    return dict(
        cat=cat, names=cat.names,
        root_text=root_text, close_text=close_text,
        root_ids=root_ids, close_ids=close_ids,
        tool_texts=tool_texts, tool_ids=tool_ids, tool_lens=tool_lens,
        overlap=overlap,
    )


def certify_prefix_layouts(orders, tables, budget):
    """编译所有 Subagent 静态文本，并逐条认证真实 Qwen 分词序列与理论块拼接 100% 一致。"""
    K = len(orders)
    prefixes = []
    leaf_ids = []
    for a in range(K):
        text = tables["root_text"] + "".join(tables["tool_texts"][t] for t in orders[a]) + tables["close_text"]
        expected = tables["root_ids"] + [x for t in orders[a] for x in tables["tool_ids"][t]] + tables["close_ids"]
        actual = encode_ids(text)
        if actual != expected:
            raise ValueError(f"Subagent {a} 静态前缀发生 BPE 分词边界漂移")
        if len(actual) > budget:
            raise ValueError(f"Subagent {a} 静态长度 {len(actual)} 超出预算 {budget}")
        prefixes.append(text)
        leaf_ids.append(actual)

    # 精确 K+1 x K 切换新增静态 token 矩阵（末行 K 表示冷启动）
    dist = np.zeros((K + 1, K), dtype=int)
    for a in range(K):
        dist[K, a] = len(leaf_ids[a])
        for b in range(K):
            dist[a, b] = 0 if a == b else len(leaf_ids[b]) - lcp_ids(leaf_ids[a], leaf_ids[b])
    return prefixes, leaf_ids, dist


def simulate_routing(orders, cores, leaf_ids, dist, y_seq, ep_seq, p_seq,
                     mode="owner_sticky", stay_delta=0.10, kv_beta=0.0):
    """在有序调用序列上执行严格因果的 Subagent 路由仿真并统计精确 KV 与覆盖指标。

    支持三种路由模式：
    - owner_only: 始终切到双塔首选工具的主属 Subagent（用于消融对照）；
    - owner_sticky: 若当前驻留 Subagent 已包含首选工具且覆盖概率差 <= stay_delta，0 切换直接复用；
    - cache_aware: 在所有包含首选工具的候选 Subagent 中，兼顾可见覆盖概率、主属偏好与实测 KV 切换成本。
    """
    K = len(orders)
    n_tools = p_seq.shape[1]
    vis_mat = np.zeros((K, n_tools), dtype=bool)
    owner = np.zeros(n_tools, dtype=int)
    for a in range(K):
        vis_mat[a, orders[a]] = True
        for t in cores[a]:
            owner[t] = a

    vis_prob = p_seq @ vis_mat.T
    top1 = p_seq.argmax(axis=1)

    prev = K
    n = len(y_seq)
    chosen_arr = np.zeros(n, dtype=int)
    fresh_arr = np.zeros(n, dtype=int)
    hit_arr = np.zeros(n, dtype=int)
    width_arr = np.zeros(n, dtype=int)
    start_arr = np.zeros(n, dtype=int)
    switch_arr = np.zeros(n, dtype=int)
    lcp_on_sw = 0
    tgt_on_sw = 0

    for i in range(n):
        if i == 0 or ep_seq[i] != ep_seq[i - 1]:
            prev = K
            start_arr[i] = 1
        t_hat = int(top1[i])
        own_a = int(owner[t_hat])

        if mode == "owner_only":
            chosen = own_a
        elif mode == "owner_sticky":
            if prev < K and vis_mat[prev, t_hat] and (vis_prob[i, own_a] - vis_prob[i, prev]) <= stay_delta:
                chosen = prev
            else:
                chosen = own_a
        elif mode == "cache_aware":
            if prev < K and vis_mat[prev, t_hat] and (vis_prob[i, own_a] - vis_prob[i, prev]) <= stay_delta:
                chosen = prev
            else:
                cand = [a for a in range(K) if vis_mat[a, t_hat]]
                chosen = max(
                    cand,
                    key=lambda a: (
                        vis_prob[i, a]
                        + (0.15 if a == own_a else 0.0)
                        - 0.02 * len(orders[a])
                        - kv_beta * dist[prev, a] / 1000.0
                    ),
                )
        else:
            raise ValueError(f"未知路由模式: {mode}")

        fresh = int(dist[prev, chosen])
        chosen_arr[i] = chosen
        fresh_arr[i] = fresh
        hit_arr[i] = int(vis_mat[chosen, y_seq[i]])
        width_arr[i] = len(orders[chosen])
        if prev < K and chosen != prev:
            switch_arr[i] = 1
            lcp_on_sw += len(leaf_ids[chosen]) - fresh
            tgt_on_sw += len(leaf_ids[chosen])
        prev = chosen

    episodes = int(start_arr.sum())
    non_cold = max(1, n - episodes)
    switches = int(switch_arr.sum())
    return dict(
        calls=n,
        episodes=episodes,
        coverage=float(hit_arr.mean()),
        hits=int(hit_arr.sum()),
        fresh_total=int(fresh_arr.sum()),
        fresh_per_ep=float(fresh_arr.sum() / max(1, episodes)),
        fresh_per_call=float(fresh_arr.mean()),
        switches=switches,
        zero_switch_rate=float((non_cold - switches) / non_cold),
        switch_lcp_ratio=float(lcp_on_sw / tgt_on_sw) if tgt_on_sw > 0 else 1.0,
        mean_width=float(width_arr.mean()),
        chosen=chosen_arr,
        fresh_arr=fresh_arr,
        hit_arr=hit_arr,
        width_arr=width_arr,
        start_arr=start_arr,
        switch_arr=switch_arr,
    )


def simulate_conformal_guarded(orders, cores, tables, y_seq, ep_seq, p_seq,
                               required_masks, focus_flags, stay_delta=0.10, budget=4096):
    """保形安全扩域仿真：优先复用已驻留或构造出的 Subagent，必要时保持连续前缀并在尾部追加缺失必需工具。"""
    K = len(orders)
    n_tools = p_seq.shape[1]
    vis_mat = np.zeros((K, n_tools), dtype=bool)
    owner = np.zeros(n_tools, dtype=int)
    for a in range(K):
        vis_mat[a, orders[a]] = True
        for t in cores[a]:
            owner[t] = a

    vis_prob = p_seq @ vis_mat.T
    top1 = p_seq.argmax(axis=1)
    root_ids, close_ids, tool_ids = tables["root_ids"], tables["close_ids"], tables["tool_ids"]
    overlap = tables["overlap"]

    n = len(y_seq)
    fresh_arr = np.zeros(n, dtype=int)
    hit_arr = np.zeros(n, dtype=int)
    width_arr = np.zeros(n, dtype=int)
    start_arr = np.zeros(n, dtype=int)
    switch_arr = np.zeros(n, dtype=int)
    expanded_arr = np.zeros(n, dtype=int)
    lcp_on_sw = 0
    tgt_on_sw = 0

    prev_ids = []
    prev_order = ()
    prev_agent = -1
    for i in range(n):
        if i == 0 or ep_seq[i] != ep_seq[i - 1]:
            prev_ids = []
            prev_order = ()
            prev_agent = -1
            start_arr[i] = 1
        t_hat = int(top1[i])
        own_a = int(owner[t_hat])
        need = [int(t) for t in np.flatnonzero(required_masks[i])]
        need_set = set(need) | {t_hat}

        # 如果上一步的驻留序列已经覆盖全部当前必需集合，低熵或扩域后直接零切换复用
        if prev_order and (need_set <= set(prev_order)) and (focus_flags[i] or len(prev_order) == n_tools):
            order_i = list(prev_order)
            chosen = prev_agent
        else:
            if prev_agent >= 0 and vis_mat[prev_agent, t_hat] and (vis_prob[i, own_a] - vis_prob[i, prev_agent]) <= stay_delta:
                chosen = prev_agent
            else:
                chosen = own_a
            base_order = list(orders[chosen])
            missing = [t for t in sorted(need_set) if t not in base_order]
            if missing and (not focus_flags[i]):
                # 扩域时尽量先保留上一步开头的连续公共工具前缀，减少重写
                target_set = set(base_order) | set(missing)
                k_keep = 0
                while k_keep < len(prev_order) and prev_order[k_keep] in target_set:
                    k_keep += 1
                kept = list(prev_order[:k_keep])
                rest = [t for t in base_order if t not in kept] + [t for t in missing if t not in kept]
                if prev_order and k_keep < len(prev_order) and rest:
                    ref_blk = prev_order[k_keep]
                    best_b = max(rest, key=lambda t: overlap[ref_blk][t])
                    rest.remove(best_b)
                    rest.insert(0, best_b)
                order_i = kept + rest
                expanded_arr[i] = 1
            else:
                order_i = base_order

        cur_ids = root_ids + [x for t in order_i for x in tool_ids[t]] + close_ids
        if len(cur_ids) > budget:
            order_i = sorted(need_set)
            cur_ids = root_ids + [x for t in order_i for x in tool_ids[t]] + close_ids

        fresh = len(cur_ids) if not prev_ids else len(cur_ids) - lcp_ids(prev_ids, cur_ids)
        fresh_arr[i] = fresh
        hit_arr[i] = int(y_seq[i] in order_i)
        width_arr[i] = len(order_i)
        if prev_ids and tuple(order_i) != prev_order:
            switch_arr[i] = 1
            lcp_on_sw += len(cur_ids) - fresh
            tgt_on_sw += len(cur_ids)
        prev_ids = cur_ids
        prev_order = tuple(order_i)
        prev_agent = chosen if not expanded_arr[i] else -1

    episodes = int(start_arr.sum())
    return dict(
        calls=n,
        episodes=episodes,
        coverage=float(hit_arr.mean()),
        fresh_per_ep=float(fresh_arr.sum() / max(1, episodes)),
        fresh_per_call=float(fresh_arr.mean()),
        mean_width=float(width_arr.mean()),
        expand_rate=float(expanded_arr.mean()),
        lcp_num=lcp_on_sw,
        lcp_den=tgt_on_sw,
        hit_arr=hit_arr,
        fresh_arr=fresh_arr,
        width_arr=width_arr,
        start_arr=start_arr,
        switch_arr=switch_arr,
    )


def lift_read_prefix(cores, read_indices, tables, sim_func, stats=None, cfg=ConstructConfig(),
                     schemas=None, names=None):
    """阶段 2.1：相关性准入 + 精确前缀树目标单调下降的共享只读前缀脊柱提升。

    安全硬不变量：
    - 只允许从 read_indices（已验证只读工具）中挑选共享前缀，绝不复制任何写工具；
    - 每个 Subagent 额外只读 token 之和 <= max_extra_read_tokens，总工具数 <= max_visible_tools。
    """
    K = len(cores)
    scopes = [list(c) for c in cores]
    tool_lens = tables["tool_lens"]
    root_len = len(tables["root_ids"]) + len(tables["close_ids"])

    if not cfg.allow_read_lift or not read_indices:
        W_zero = np.zeros((K, K), dtype=np.float64)
        orders, forest = compile_prefix_tree(scopes, tool_lens, W_zero, cfg.dp_limit, tables["overlap"])
        return scopes, orders, forest

    # 分支 A：零样本无轨迹模式（根据隐空间相似度与参数接口先验提升高复用只读前缀）
    if stats is None:
        prior = _zero_trace_prior(sim_func, [i in set(read_indices) for i in range(len(tool_lens))],
                                  schemas, names)
        D, T_p = prior["D"], prior["T"]
        W_prior = np.zeros((K, K), dtype=np.float64)
        for a in range(K):
            for b in range(a + 1, K):
                w = float(T_p[np.ix_(cores[a], cores[b])].sum() + T_p[np.ix_(cores[b], cores[a])].sum())
                W_prior[a, b] = W_prior[b, a] = w

        # 选出对多个功能核心具备显著数据依赖或隐空间语义亲和的只读工具作为共享前脊
        for r in read_indices:
            aff_leaves = []
            for a in range(K):
                if r in scopes[a]:
                    continue
                idx = list(cores[a])
                dep_score = float(D[idx, r].sum())
                sem_score = float(np.max(sim_func[idx, r]))
                extra_tok = sum(tool_lens[t] for t in scopes[a] if t not in cores[a]) + tool_lens[r]
                tot_tok = root_len + sum(tool_lens[t] for t in scopes[a]) + tool_lens[r]
                if ((dep_score > 0.25 / len(tool_lens) or sem_score > 0.32)
                        and len(scopes[a]) + 1 <= cfg.max_visible_tools
                        and extra_tok <= cfg.max_extra_read_tokens
                        and tot_tok <= cfg.budget):
                    aff_leaves.append((dep_score + 0.3 * max(0.0, sem_score), a))
            # 仅当该只读工具被至少 2 个不同功能核心依赖时，将其提升到最相关的局部共享族群
            if len(aff_leaves) >= 2:
                aff_leaves.sort(reverse=True)
                for _, a in aff_leaves[:min(len(aff_leaves), 6)]:
                    extra_tok = sum(tool_lens[t] for t in scopes[a] if t not in cores[a]) + tool_lens[r]
                    tot_tok = root_len + sum(tool_lens[t] for t in scopes[a]) + tool_lens[r]
                    if (len(scopes[a]) + 1 <= cfg.max_visible_tools
                            and extra_tok <= cfg.max_extra_read_tokens
                            and tot_tok <= cfg.budget):
                        scopes[a].append(r)

        orders, forest = compile_prefix_tree(scopes, tool_lens, W_prior, cfg.dp_limit, tables["overlap"])
        return scopes, orders, forest

    # 分支 B：训练折轨迹协同模式（严格只读 train 折数据，直接在精确树回放目标上贪心单调下降）
    y_tr, ep_tr, p_oof = stats["y_tr"], stats["ep_tr"], stats["p_oof"]
    T, D, M = stats["T"], stats["D"], stats["M"]
    own = {t: a for a, c in enumerate(cores) for t in c}
    top_oof = p_oof.argmax(axis=1)

    def is_relevant(r, a):
        idx = list(cores[a])
        flow_w = float(T[idx, r].sum() + T[r, idx].sum() + D[idx, r].sum() + M[r, idx].sum() + M[idx, r].sum())
        return flow_w >= cfg.min_flow_rel

    def build_W(cur_scopes):
        W = np.zeros((K, K), dtype=np.float64)
        prev = -1
        for i in range(len(y_tr)):
            if i == 0 or ep_tr[i] != ep_tr[i - 1]:
                prev = own[int(top_oof[i])]
                continue
            t_hat = int(top_oof[i])
            cur = prev if t_hat in cur_scopes[prev] else own[t_hat]
            if cur != prev:
                W[prev, cur] += 1.0
                W[cur, prev] += 1.0
            prev = cur
        return W

    # 内层贪心搜索阶段：分量 > 10 时使用快速层次树加速评估，定稿后再用精确子集 DP 求解
    inner_dp_limit = min(cfg.dp_limit, 10)

    def score_scopes(cur_scopes, dp_lim=inner_dp_limit):
        W = build_W(cur_scopes)
        orders, forest = compile_prefix_tree(cur_scopes, tool_lens, W, dp_lim, None)
        leaf_ids = [
            tables["root_ids"] + [x for t in orders[a] for x in tables["tool_ids"][t]] + tables["close_ids"]
            for a in range(K)
        ]
        dist = np.zeros((K + 1, K), dtype=int)
        for a in range(K):
            dist[K, a] = len(leaf_ids[a])
            for b in range(K):
                dist[a, b] = 0 if a == b else len(leaf_ids[b]) - lcp_ids(leaf_ids[a], leaf_ids[b])
        ev = simulate_routing(orders, cores, leaf_ids, dist, y_tr, ep_tr, p_oof, mode="owner_sticky")
        sw_rate = ev["switches"] / max(1, len(y_tr))
        obj = (
            ev["fresh_per_call"]
            + cfg.lift_w_sw * sw_rate
            + cfg.lift_w_miss * (1.0 - ev["coverage"])
            + cfg.lift_w_width * (ev["mean_width"] - 1.0)
        )
        return obj, orders, forest, W

    best_obj, best_orders, best_forest, best_W = score_scopes(scopes)
    for _ in range(cfg.max_lift_steps):
        improved = None
        for r in read_indices:
            eligible = []
            for a in range(K):
                if r in scopes[a] or not is_relevant(r, a):
                    continue
                extra_tok = sum(tool_lens[t] for t in scopes[a] if t not in cores[a]) + tool_lens[r]
                tot_tok = root_len + sum(tool_lens[t] for t in scopes[a]) + tool_lens[r]
                if (len(scopes[a]) + 1 <= cfg.max_visible_tools
                        and extra_tok <= cfg.max_extra_read_tokens
                        and tot_tok <= cfg.budget):
                    eligible.append(a)
                    trial = [list(s) for s in scopes]
                    trial[a].append(r)
                    obj, orders, forest, W = score_scopes(trial)
                    if obj < best_obj - 1e-4 and (improved is None or obj < improved[0]):
                        improved = (obj, trial, orders, forest, W)
            # 族群共享脊柱挂载：一次性将高频只读工具提升为所有相关功能核的公共前缀
            if len(eligible) >= 2:
                trial = [list(s) for s in scopes]
                for a in eligible:
                    trial[a].append(r)
                obj, orders, forest, W = score_scopes(trial)
                if obj < best_obj - 1e-4 and (improved is None or obj < improved[0]):
                    improved = (obj, trial, orders, forest, W)
        if improved is None:
            break
        best_obj, scopes, best_orders, best_forest, best_W = improved

    # 最终定稿：用完整 dp_limit + 分叉点 token 重合精调重新编译最终前缀树
    final_orders, final_forest = compile_prefix_tree(scopes, tool_lens, best_W, cfg.dp_limit, tables["overlap"])
    return scopes, final_orders, final_forest


def compute_cohesion_metrics(cores, orders, sim_key, sim_pol, sim_func, read_mask):
    """计算构造出的 Subagent 集合的功能内聚度定量指标（衡量“尽量功能类似”）。"""
    K = len(cores)
    n = len(read_mask)

    # 1. 多工具核心内部平均工具隐向量余弦 & 去偏规则余弦 & 综合功能余弦
    pair_key, pair_pol, pair_func = [], [], []
    weighted_key_sum = weighted_pol_sum = weighted_func_sum = 0.0
    multi_tools = 0
    rw_mixed_cores = 0
    for c in cores:
        if len(c) < 2:
            continue
        k = len(c)
        multi_tools += k
        ks = [sim_key[c[i], c[j]] for i in range(k) for j in range(i + 1, k)]
        ps = [sim_pol[c[i], c[j]] for i in range(k) for j in range(i + 1, k)]
        fs = [sim_func[c[i], c[j]] for i in range(k) for j in range(i + 1, k)]
        pair_key.extend(ks)
        pair_pol.extend(ps)
        pair_func.extend(fs)
        weighted_key_sum += k * float(np.mean(ks))
        weighted_pol_sum += k * float(np.mean(ps))
        weighted_func_sum += k * float(np.mean(fs))
        r_vals = {bool(read_mask[t]) for t in c}
        if len(r_vals) > 1:
            rw_mixed_cores += 1

    # 2. 双塔隐空间轮廓系数（Silhouette Score，使用 1 - sim_key 作为余弦距离）
    owner = np.zeros(n, dtype=int)
    for a, c in enumerate(cores):
        for t in c:
            owner[t] = a
    sil_vals = []
    for i in range(n):
        same = [j for j in cores[owner[i]] if j != i]
        if not same:
            sil_vals.append(0.0)
            continue
        a_i = float(np.mean([1.0 - sim_key[i, j] for j in same]))
        b_i = min(
            float(np.mean([1.0 - sim_key[i, j] for j in cores[c_idx]]))
            for c_idx in range(K) if c_idx != owner[i]
        ) if K > 1 else a_i
        sil_vals.append((b_i - a_i) / max(a_i, b_i, 1e-8))

    # 3. 核内最小成对工具余弦（检验是否存在“乱拼盘”的极端负相关工具对）
    min_intra_key = float(min(pair_key)) if pair_key else 1.0
    neg_pairs = sum(1 for v in pair_key if v < 0.0)

    return dict(
        leaves=K,
        multi_core_count=sum(1 for c in cores if len(c) >= 2),
        core_intra_key_cos=float(weighted_key_sum / multi_tools) if multi_tools else 1.0,
        core_intra_pol_cos=float(weighted_pol_sum / multi_tools) if multi_tools else 1.0,
        core_intra_func_cos=float(weighted_func_sum / multi_tools) if multi_tools else 1.0,
        min_intra_key_cos=min_intra_key,
        neg_key_pairs=int(neg_pairs),
        total_intra_pairs=len(pair_key),
        latent_silhouette=float(np.mean(sil_vals)),
        rw_mixed_cores=int(rw_mixed_cores),
        shared_read_copies=int(sum(len(orders[a]) - len(cores[a]) for a in range(K))),
    )


def build_subagent_prototypes(K_mat, cores, orders):
    """阶段 3：直接从双塔文档塔向量编译每个 Subagent 的 96 维隐空间原型键（零额外参数）。"""
    # 核心原型键：表征该 Subagent 的核心专长功能，天然支持开放集零生成路由 q' @ e_a
    E_core = np.stack([K_mat[list(c)].mean(axis=0) for c in cores])
    E_core = E_core / np.maximum(np.linalg.norm(E_core, axis=1, keepdims=True), 1e-8)

    # 综合能力原型键：兼顾核心功能（权重 1.0）与共享只读前缀能力（权重 0.25）
    E_full = []
    for a, c in enumerate(cores):
        c_set = set(c)
        shared = [t for t in orders[a] if t not in c_set]
        vec = K_mat[list(c)].mean(axis=0)
        if shared:
            vec = vec + 0.25 * K_mat[shared].mean(axis=0)
        E_full.append(vec / max(float(np.linalg.norm(vec)), 1e-8))
    E_full = np.stack(E_full)
    return E_core, E_full


def eval_prototype_routing(domain, fold, K_mat, cores, orders, test_idx, y_test):
    """评估双塔 96 维原型键直连路由 q' @ e_a 的命中覆盖率（验证隐空间几何可路由性）。"""
    t, p, _ = load_docs(domain)
    net = load_probe(domain, fold)
    X = torch.from_numpy(np.load(ROOT / domain / "incremental.npy")[test_idx])
    with torch.no_grad():
        K_t, P_t = net.keys(t, p)
        _, _, clauses = net(X, (K_t, P_t))
        q = F.normalize(net.query(((X - net.mean) / net.scale).clamp(-6, 6)))
        q_prime = F.normalize(q + 0.25 * (clauses.softmax(-1) @ P_t)).numpy()

    E_core, E_full = build_subagent_prototypes(K_mat, cores, orders)
    vis = np.zeros((len(cores), len(K_mat)), dtype=bool)
    for a in range(len(cores)):
        vis[a, orders[a]] = True
    pred_core = (q_prime @ E_core.T).argmax(axis=1)
    pred_full = (q_prime @ E_full.T).argmax(axis=1)
    return dict(
        proto_core_cov=float(vis[pred_core, y_test].mean()),
        proto_full_cov=float(vis[pred_full, y_test].mean()),
        proto_core_hits=vis[pred_core, y_test].astype(int),
    )


def construct_subagents(domain, fold=0, cfg=ConstructConfig(), use_trace=True):
    """对指定领域与折执行完整的三阶段功能-前缀协同 Subagent 构造并校验全部安全不变量。"""
    t0 = perf_counter()
    space = extract_latent_space(domain, fold=fold, use_trace=use_trace, pol_weight=cfg.pol_weight)
    pack = space["pack"]
    names = pack["names"]
    n = len(names)

    schemas, policy = inventory(INPUT / domain)
    tables = build_block_tokenizer_tables(schemas, policy)
    if tables["names"] != names:
        raise ValueError("双塔工具目录与 schema 目录未对齐")

    stats = extract_tau_train_stats(domain, fold, n) if use_trace else None
    flow = read(ROOT.parent / "scoped" / "flow" / f"{domain}.json")
    read_tools = set(flow["read_tools"])
    read_mask = [nm in read_tools for nm in names]
    read_indices = [i for i, m in enumerate(read_mask) if m]

    trunk = len(tables["root_ids"]) + len(tables["close_ids"])
    cores, proof = solve_functional_cores(
        space["feat"], space["sim_func"], tables["tool_lens"], read_mask,
        stats=stats, trunk=trunk, cfg=cfg, schemas=schemas, names=names,
    )
    scopes, orders, forest = lift_read_prefix(
        cores, read_indices, tables, space["sim_func"],
        stats=stats, cfg=cfg, schemas=schemas, names=names,
    )

    # 安全不变量强校验：每个工具唯一主属、写工具 0 复制、全目录 100% 覆盖
    owned_all = [t for c in cores for t in c]
    if sorted(owned_all) != list(range(n)):
        raise RuntimeError("功能核心未构成全工具集的互斥覆盖")
    write_set = {i for i, m in enumerate(read_mask) if not m}
    for a in range(len(cores)):
        extra = set(orders[a]) - set(cores[a])
        if extra & write_set:
            raise RuntimeError(f"安全违规：Subagent {a} 试图复制写工具 {extra & write_set}")
        if set(orders[a]) != set(scopes[a]):
            raise RuntimeError(f"前缀树排序改变了 Subagent {a} 的可见工具集合")

    prefixes, leaf_ids, dist = certify_prefix_layouts(orders, tables, cfg.budget)
    cohesion = compute_cohesion_metrics(cores, orders, space["sim_key"], space["sim_pol"], space["sim_func"], read_mask)
    E_core, E_full = build_subagent_prototypes(space["K"], cores, orders)

    # 关联每个 Subagent 最相关的业务规则章节（用于可解释展示与按需条款加载）
    comp = Compiler(load_policy_pack(domain))
    sec_link = normalize(space["link"] @ comp.membership)
    unit_titles = [pack["meta"][u[0]]["title"] or pack["meta"][u[0]]["doc"] for u in comp.units]

    agents = []
    for a, c in enumerate(cores):
        c_set = set(c)
        shared_ids = [t for t in orders[a] if t not in c_set]
        own_ids = [t for t in orders[a] if t in c_set]
        sec_scores = sec_link[list(c)].mean(axis=0)
        top_sec = int(sec_scores.argmax())
        tc = float(np.mean([space["sim_key"][c[i], c[j]] for i in range(len(c)) for j in range(i + 1, len(c))])) if len(c) > 1 else 1.0
        agents.append(dict(
            id=a,
            owned=[names[i] for i in own_ids],
            shared_prefix=[names[i] for i in shared_ids],
            order=[names[i] for i in orders[a]],
            order_ids=list(orders[a]),
            owned_ids=list(c),
            tokens=len(leaf_ids[a]),
            core_key_cos=round(tc, 4),
            top_policy_section=unit_titles[top_sec],
            has_write=any(not read_mask[i] for i in c),
        ))

    return dict(
        domain=domain,
        fold=fold,
        use_trace=use_trace,
        seconds=round(perf_counter() - t0, 3),
        config=asdict(cfg),
        proof=proof,
        cohesion=cohesion,
        agents=agents,
        cores=cores,
        orders=orders,
        forest=forest,
        prefixes=prefixes,
        leaf_ids=leaf_ids,
        dist=dist,
        E_core=E_core,
        E_full=E_full,
        tables=tables,
        space=space,
        read_mask=read_mask,
        names=names,
    )


def select_cal_routing_params(built, y_cal, ep_cal, p_cal):
    """严格在独立校准折 cal 上选择零切换容差 stay_delta 与缓存权重 kv_beta。"""
    best = None
    for mode in ("owner_sticky", "cache_aware"):
        deltas = (0.05, 0.10, 0.15)
        betas = (0.0,) if mode == "owner_sticky" else (0.05, 0.15, 0.30)
        for d in deltas:
            for b in betas:
                ev = simulate_routing(
                    built["orders"], built["cores"], built["leaf_ids"], built["dist"],
                    y_cal, ep_cal, p_cal, mode=mode, stay_delta=d, kv_beta=b,
                )
                # 综合校准效用：高覆盖优先 + 单位请求新增静态 token 最小化
                score = ev["fresh_per_call"] + 900.0 * (1.0 - ev["coverage"])
                if best is None or score < best[0]:
                    best = (score, mode, d, b)
    _, mode, stay_delta, kv_beta = best
    return dict(mode=mode, stay_delta=stay_delta, kv_beta=kv_beta)


def evaluate_tau_domain(domain):
    """在 τ-bench 域上执行严格 5 折用户隔离的全方位对比与消融实验。"""
    with np.load(ROOT.parent / "scoped" / domain / "steps.npz") as s:
        y_all = s["y"]
        ep_all = s["episode"]
        fold_all = s["fold"]
        user_all = s["user"]
        names = s["names"].tolist()

    schemas, policy = inventory(INPUT / domain)
    tables = build_block_tokenizer_tables(schemas, policy)
    flow = read(ROOT.parent / "scoped" / "flow" / f"{domain}.json")
    read_tools = set(flow["read_tools"])
    read_mask = [nm in read_tools for nm in names]
    part_slots = read(ROOT.parent / "partition" / domain / "serial" / "2560" / "plans.json")["serial"]["slots"]
    part_cores = [tuple(names.index(x) for x in sl["tools"]) for sl in part_slots]
    part_orders = {a: list(c) for a, c in enumerate(part_cores)}
    _, part_leaf_ids, part_dist = certify_prefix_layouts(part_orders, tables, 4096)

    # 114 个标准配对委派样本索引（用于和 DELEGATION.md 对照）
    probe_samples = read(ROOT.parent / "scoped" / "probe" / "sample.json")
    probe_indices = {r["index"] for r in probe_samples if r["domain"] == domain}

    # 汇总容器
    call_mask = y_all >= 0
    n_calls = int(call_mask.sum())
    call_positions = np.flatnonzero(call_mask)
    pos_map = {int(idx): i for i, idx in enumerate(call_positions)}

    backends = ("stream", "stream_fusion")
    arm_names = (
        "partition_6",
        "scoped_auto",
        "subagent_zero_trace",
        "subagent_core_only",
        "subagent_flat_order",
        "subagent_compact",
        "subagent_balanced",
        "subagent_conformal_guard",
    )

    records = {b: {arm: dict(hit=np.zeros(n_calls), fresh=np.zeros(n_calls),
                             width=np.zeros(n_calls), start=np.zeros(n_calls),
                             sw=np.zeros(n_calls), lcp_num=0, lcp_den=0)
                   for arm in arm_names} for b in backends}
    proto_hits = {k: np.zeros(n_calls) for k in ("partition_6", "scoped_auto", "subagent_core_only", "subagent_balanced")}
    cohesion_by_arm = {k: [] for k in ("partition_6", "scoped_auto", "subagent_zero_trace",
                                       "subagent_core_only", "subagent_compact", "subagent_balanced")}
    fold_snapshots = []

    for f in range(5):
        test_call = np.flatnonzero((fold_all == f) & call_mask)
        cal_call = np.flatnonzero((fold_all == (f + 1) % 5) & call_mask)
        y_te, ep_te = y_all[test_call], ep_all[test_call]
        y_cal, ep_cal = y_all[cal_call], ep_all[cal_call]
        out_pos = np.array([pos_map[int(i)] for i in test_call])

        # 构造本方案各变体（全部严格仅使用 fold f 的 train 折！）
        b_bal = construct_subagents(domain, f, PRESETS["balanced"], use_trace=True)
        b_cmp = construct_subagents(domain, f, PRESETS["compact"], use_trace=True)
        b_core = construct_subagents(domain, f, PRESETS["core_only"], use_trace=True)
        b_zs = construct_subagents(domain, f, PRESETS["balanced"], use_trace=False)

        # 消融：与 balanced 相同的可见工具集，但把共享只读工具放到专属核末尾（破坏前缀复用）
        flat_orders = {
            a: [i for i in b_bal["orders"][a] if i in b_bal["cores"][a]]
               + [i for i in b_bal["orders"][a] if i not in b_bal["cores"][a]]
            for a in range(len(b_bal["cores"]))
        }
        _, flat_leaf_ids, flat_dist = certify_prefix_layouts(flat_orders, tables, 4096)

        # 加载上轮 scoped 自动分组（无节点标签的公平模板下按真实 token 复算）
        sc_plan = read(ROOT.parent / "scoped" / domain / f"plan{f}.json")["groups"]
        sc_cores = [tuple(names.index(x) for x in g["owned"]) for g in sc_plan]
        sc_orders = {a: [names.index(x) for x in g["tools"]] for a, g in enumerate(sc_plan)}
        _, sc_leaf_ids, sc_dist = certify_prefix_layouts(sc_orders, tables, 4096)

        # 计算各方案的功能内聚指标（统一在当前折双塔隐空间度量）
        sp = b_bal["space"]
        cohesion_by_arm["partition_6"].append(
            compute_cohesion_metrics(part_cores, part_orders, sp["sim_key"], sp["sim_pol"], sp["sim_func"], read_mask))
        cohesion_by_arm["scoped_auto"].append(
            compute_cohesion_metrics(sc_cores, sc_orders, sp["sim_key"], sp["sim_pol"], sp["sim_func"], read_mask))
        cohesion_by_arm["subagent_zero_trace"].append(b_zs["cohesion"])
        cohesion_by_arm["subagent_core_only"].append(b_core["cohesion"])
        cohesion_by_arm["subagent_compact"].append(b_cmp["cohesion"])
        cohesion_by_arm["subagent_balanced"].append(b_bal["cohesion"])

        # 双塔 96 维原型键直连路由评测（零查表、验证开放集能力）
        for key, crs, ords in (
            ("partition_6", part_cores, part_orders),
            ("scoped_auto", sc_cores, sc_orders),
            ("subagent_core_only", b_core["cores"], b_core["orders"]),
            ("subagent_balanced", b_bal["cores"], b_bal["orders"]),
        ):
            pr = eval_prototype_routing(domain, f, sp["K"], crs, ords, test_call, y_te)
            proto_hits[key][out_pos] = pr["proto_core_hits"]

        # 分别在纯隐状态（stream）与流式融合（stream_fusion）两种双塔后端上评测
        for backend in backends:
            with np.load(ROOT / backend / domain / f"fold{f}.npz") as z:
                p_cal = softmax(z["tool"][cal_call], axis=1)
                p_te = softmax(z["tool"][test_call], axis=1)
            with np.load(ROOT / backend / f"{domain}.npz") as sz:
                req_mask_te = sz["required"][test_call]
                focus_te = sz["focus"][test_call]

            # 在独立校准折 cal 上选择路由切换超参
            rc_bal = select_cal_routing_params(b_bal, y_cal, ep_cal, p_cal)
            rc_cmp = select_cal_routing_params(b_cmp, y_cal, ep_cal, p_cal)
            rc_zs = select_cal_routing_params(b_zs, y_cal, ep_cal, p_cal)

            arm_evals = {
                "partition_6": simulate_routing(part_orders, part_cores, part_leaf_ids, part_dist,
                                                y_te, ep_te, p_te, mode="owner_only"),
                "scoped_auto": simulate_routing(sc_orders, sc_cores, sc_leaf_ids, sc_dist,
                                                y_te, ep_te, p_te, mode="owner_only"),
                "subagent_zero_trace": simulate_routing(b_zs["orders"], b_zs["cores"], b_zs["leaf_ids"], b_zs["dist"],
                                                        y_te, ep_te, p_te, **rc_zs),
                "subagent_core_only": simulate_routing(b_core["orders"], b_core["cores"], b_core["leaf_ids"], b_core["dist"],
                                                       y_te, ep_te, p_te, mode="owner_only"),
                "subagent_flat_order": simulate_routing(flat_orders, b_bal["cores"], flat_leaf_ids, flat_dist,
                                                        y_te, ep_te, p_te, **rc_bal),
                "subagent_compact": simulate_routing(b_cmp["orders"], b_cmp["cores"], b_cmp["leaf_ids"], b_cmp["dist"],
                                                     y_te, ep_te, p_te, **rc_cmp),
                "subagent_balanced": simulate_routing(b_bal["orders"], b_bal["cores"], b_bal["leaf_ids"], b_bal["dist"],
                                                      y_te, ep_te, p_te, **rc_bal),
            }
            for arm, ev in arm_evals.items():
                rec = records[backend][arm]
                rec["hit"][out_pos] = ev["hit_arr"]
                rec["fresh"][out_pos] = ev["fresh_arr"]
                rec["width"][out_pos] = ev["width_arr"]
                rec["start"][out_pos] = ev["start_arr"]
                rec["sw"][out_pos] = ev["switch_arr"]
                # 累计切换步 LCP 分子分母
                if ev["switches"] > 0:
                    leaf_lens = np.array([len(x) for x in (
                        part_leaf_ids if arm == "partition_6" else
                        sc_leaf_ids if arm == "scoped_auto" else
                        b_zs["leaf_ids"] if arm == "subagent_zero_trace" else
                        b_core["leaf_ids"] if arm == "subagent_core_only" else
                        flat_leaf_ids if arm == "subagent_flat_order" else
                        b_cmp["leaf_ids"] if arm == "subagent_compact" else b_bal["leaf_ids"]
                    )])
                    sw_idx = ev["switch_arr"] == 1
                    tgt = int(leaf_lens[ev["chosen"][sw_idx]].sum())
                    fr = int(ev["fresh_arr"][sw_idx].sum())
                    rec["lcp_num"] += tgt - fr
                    rec["lcp_den"] += tgt

            # 保形安全扩域模式
            ev_cg = simulate_conformal_guarded(
                b_bal["orders"], b_bal["cores"], tables, y_te, ep_te, p_te,
                req_mask_te, focus_te, stay_delta=rc_bal["stay_delta"],
            )
            rec_cg = records[backend]["subagent_conformal_guard"]
            rec_cg["hit"][out_pos] = ev_cg["hit_arr"]
            rec_cg["fresh"][out_pos] = ev_cg["fresh_arr"]
            rec_cg["width"][out_pos] = ev_cg["width_arr"]
            rec_cg["start"][out_pos] = ev_cg["start_arr"]
            rec_cg["sw"][out_pos] = ev_cg["switch_arr"]
            rec_cg["lcp_num"] += ev_cg["lcp_num"]
            rec_cg["lcp_den"] += ev_cg["lcp_den"]

        if f == 0:
            # 保存 fold 0 的完整构造快照供可视化与复核
            fold_snapshots.append(dict(
                fold=0,
                balanced=dict(agents=b_bal["agents"], forest=b_bal["forest"], cohesion=b_bal["cohesion"],
                              proof=b_bal["proof"], seconds=b_bal["seconds"]),
                compact=dict(agents=b_cmp["agents"], forest=b_cmp["forest"], cohesion=b_cmp["cohesion"]),
                zero_trace=dict(agents=b_zs["agents"], forest=b_zs["forest"], cohesion=b_zs["cohesion"]),
                partition_6=[dict(id=i, owned=sl["tools"], shared_prefix=[], order=sl["tools"])
                             for i, sl in enumerate(part_slots)],
            ))

    # 汇总统计与按用户簇配对 5,000 次 bootstrap 95% 区间
    users_call = user_all[call_mask]
    probe_mask = np.array([int(idx) in probe_indices for idx in call_positions], dtype=bool)

    # 读取已有动态保形集合（latent_sets）基准及硬件延迟标定系数作参考对照
    dynamic_ref = {}
    hw_cost = read(ROOT / "stream" / f"{domain}.json")["cost"]
    for backend in backends:
        s_json = read(ROOT / backend / f"{domain}.json")
        lvl = s_json["pooled"]["90"]
        dynamic_ref[backend] = dict(
            coverage=lvl["mask"]["all_calls"],
            fresh_per_call=lvl["fresh"],
            fresh_per_ep=float(lvl["fresh"] * lvl["calls"] / max(1, lvl["cold"])),
            mean_width=lvl["mask"]["width"],
            sorted_fresh_per_call=lvl["sorted_fresh"],
            modeled_prompt_ms=lvl["modeled_prompt_ms"],
        )

    def summarize_arm(rec):
        eps = float(rec["start"].sum())
        non_cold = max(1.0, n_calls - eps)
        sw = float(rec["sw"].sum())
        fresh_call = float(rec["fresh"].mean())
        sw_rate = sw / n_calls
        prompt_ms = (
            hw_cost["intercept_ms"]
            + hw_cost["ms_per_new_token"] * (fresh_call + 32.0)
            + hw_cost["switch_ms"] * sw_rate
        )
        return dict(
            calls=n_calls,
            episodes=int(eps),
            coverage=float(rec["hit"].mean()),
            probe_hits=int(rec["hit"][probe_mask].sum()),
            probe_n=int(probe_mask.sum()),
            fresh_per_ep=float(rec["fresh"].sum() / max(1.0, eps)),
            fresh_per_call=fresh_call,
            modeled_prompt_ms=float(prompt_ms),
            switches=int(sw),
            zero_switch_rate=float((non_cold - sw) / non_cold),
            switch_lcp_ratio=float(rec["lcp_num"] / rec["lcp_den"]) if rec["lcp_den"] > 0 else 1.0,
            mean_width=float(rec["width"].mean()),
        )

    def paired_ci(a_rec, b_rec):
        # 覆盖率差（百分点）与每段静态 token 差（正值表示 a 比 b 多算，负值表示 a 省 token）
        cov_diff = bootstrap(users_call, (a_rec["hit"] - b_rec["hit"]) * 100.0)
        # 按用户聚合并以每用户 episode 数加权计算每段 token 差
        _, uid = np.unique(users_call, return_inverse=True)
        nu = int(uid.max()) + 1
        draws = np.random.default_rng(42).integers(nu, size=(5000, nu))
        d_tok = np.bincount(uid, weights=a_rec["fresh"] - b_rec["fresh"])
        ep_u = np.bincount(uid, weights=a_rec["start"])
        vals = d_tok[draws].sum(axis=1) / np.maximum(ep_u[draws].sum(axis=1), 1.0)
        tok_diff = [
            float(d_tok.sum() / max(1.0, ep_u.sum())),
            float(np.quantile(vals, 0.025)),
            float(np.quantile(vals, 0.975)),
        ]
        return dict(coverage_pp=cov_diff, fresh_per_ep_delta=tok_diff)

    summary_out = dict(
        domain=domain,
        calls=n_calls,
        users=int(len(np.unique(users_call))),
        names=names,
        read_tools=sorted(read_tools),
        cohesion={
            arm: {
                k: float(np.mean([row[k] for row in rows]))
                for k in rows[0]
            }
            for arm, rows in cohesion_by_arm.items()
        },
        prototype_routing={
            k: dict(coverage=float(v.mean()), probe_hits=int(v[probe_mask].sum()), probe_n=int(probe_mask.sum()))
            for k, v in proto_hits.items()
        },
        prototype_delta_vs_partition=bootstrap(users_call, (proto_hits["subagent_balanced"] - proto_hits["partition_6"]) * 100.0),
        dynamic_conformal_90_ref=dynamic_ref,
        backends={},
        fold0=fold_snapshots[0],
    )

    for backend in backends:
        arms_sum = {arm: summarize_arm(records[backend][arm]) for arm in arm_names}
        deltas = {
            "balanced_minus_partition": paired_ci(records[backend]["subagent_balanced"], records[backend]["partition_6"]),
            "balanced_minus_scoped": paired_ci(records[backend]["subagent_balanced"], records[backend]["scoped_auto"]),
            "balanced_minus_flat_order": paired_ci(records[backend]["subagent_balanced"], records[backend]["subagent_flat_order"]),
            "compact_minus_partition": paired_ci(records[backend]["subagent_compact"], records[backend]["partition_6"]),
            "compact_minus_scoped": paired_ci(records[backend]["subagent_compact"], records[backend]["scoped_auto"]),
        }
        summary_out["backends"][backend] = dict(arms=arms_sum, paired_95ci=deltas)

    write(OUT / f"{domain}.json", summary_out)
    return summary_out


def evaluate_car_domain():
    """在座舱 CAR-bench 70 工具大规模域上验证隐空间功能-前缀协同构造与 700 留出任务回放。"""
    from data import TOOLS, LINKS, refs, ROOT as WORKSPACE_ROOT

    t0 = perf_counter()
    space = extract_latent_space("car", fold=0, use_trace=True, pol_weight=0.45)
    pack = space["pack"]
    names = pack["names"]
    n = len(names)
    idx_map = {k: i for i, k in enumerate(names)}

    # 读取只读工具权限元数据（与 scoped_compile.py 保持一致）
    perms = read(WORKSPACE_ROOT / "CockpitAgent" / "trace_pilot" / "simulator" / "car_bench_tools.json")
    read_tools = {
        k for k, v in perms.items()
        if k in TOOLS and v["kind"] == "read"
        and all(v.get(field) == TOOLS[k]["function"].get(field) for field in ("description", "parameters"))
    }
    read_mask = [nm in read_tools for nm in names]
    read_indices = [i for i, m in enumerate(read_mask) if m]

    # 严格按已有 dev/pool 划分（300 开发任务构建，700 留出测试任务评估）
    split = read(ROOT.parent / "split.json")
    if set(split["dev"]) & set(split["pool"]):
        raise ValueError("CAR-bench dev 与 pool 划分存在重叠")

    def load_calls(ids_set):
        rows = []
        for task in refs(set(ids_set)).values():
            seq = [idx_map[c["name"]] for turn in task["turns"] for c in turn["calls"]]
            if seq:
                rows.append(seq)
        return rows

    dev_seqs = load_calls(split["dev"])
    test_seqs = load_calls(split["pool"])

    # 从 300 开发任务构造统计量
    y_dev = np.array([t for seq in dev_seqs for t in seq], dtype=int)
    ep_dev = np.array([ei for ei, seq in enumerate(dev_seqs) for _ in seq], dtype=int)
    nc = len(y_dev)
    f = np.bincount(y_dev, minlength=n) / max(1, nc)
    valid = ep_dev[1:] == ep_dev[:-1]
    T = np.zeros((n, n), dtype=np.float64)
    np.add.at(T, (y_dev[1:][valid], y_dev[:-1][valid]), 1.0)
    T /= max(1, nc)
    # 无分类器时，以隐空间功能相似邻域 + 同序列共现构造轻量平滑混淆先验
    M = np.zeros((n, n), dtype=np.float64)
    D = np.zeros((n, n), dtype=np.float64)
    for seq in dev_seqs:
        for i in range(len(seq)):
            for j in range(i + 1, min(len(seq), i + 4)):
                if read_mask[seq[i]] and not read_mask[seq[j]]:
                    D[seq[j], seq[i]] += 1.0
    D /= max(1, nc)

    # 仅使用与 scoped_compile.py 相同的轻量通用策略壳，公平横向对比 70 工具目录构造
    policy_shell = "Only propose calls. Never execute any actions."
    tables = build_block_tokenizer_tables(TOOLS, policy_shell)
    trunk = len(tables["root_ids"]) + len(tables["close_ids"])

    # 为 70 工具多子系统场景设定凝聚与提升超参（尺度无关量纲下，兼顾子系统功能内聚、零切换读写闭环与跨叶前缀复用）
    car_cfg = ConstructConfig(
        pol_weight=0.65,
        max_core_tools=4,
        tau_centroid=0.35,
        tau_pair=0.30,
        min_pair_sim=-0.10,
        lam_coh=85.0,
        lam_conf=0.0,
        lam_rw=100.0,
        lam_w=16.0,
        gamma_core=18.0,
        max_visible_tools=6,
        max_extra_read_tokens=420,
        budget=2560,
        min_flow_rel=0.005,
        lift_w_sw=32.0,
        lift_w_miss=0.0,
        lift_w_width=12.0,
        max_lift_steps=20,
        dp_limit=10,
    )
    car_zs_cfg = ConstructConfig(
        pol_weight=0.65,
        max_core_tools=4,
        tau_centroid=0.40,
        tau_pair=0.30,
        min_pair_sim=-0.10,
        lam_coh=100.0,
        lam_conf=0.0,
        lam_rw=100.0,
        lam_w=16.0,
        gamma_core=18.0,
        max_visible_tools=5,
        max_extra_read_tokens=180,
        budget=2560,
        dp_limit=10,
    )

    # 伪造开发折精确单热概率矩阵（与 scoped_compile.py 一致，使用参考动作模拟路由）
    p_dev = np.zeros((nc, n), dtype=np.float64)
    p_dev[np.arange(nc), y_dev] = 1.0
    stats_dev = dict(f=f, T=T, M=M, D=D, y_tr=y_dev, ep_tr=ep_dev, p_oof=p_dev)

    # 构造两种模式：有开发轨迹协同 vs 零样本无轨迹
    cores_dev, proof_dev = solve_functional_cores(
        space["feat"], space["sim_func"], tables["tool_lens"], read_mask,
        stats=stats_dev, trunk=trunk, cfg=car_cfg, schemas=TOOLS, names=names,
    )
    _, orders_dev, forest_dev = lift_read_prefix(
        cores_dev, read_indices, tables, space["sim_func"],
        stats=stats_dev, cfg=car_cfg, schemas=TOOLS, names=names,
    )
    cores_zs, proof_zs = solve_functional_cores(
        space["feat"], space["sim_func"], tables["tool_lens"], read_mask,
        stats=None, trunk=trunk, cfg=car_zs_cfg, schemas=TOOLS, names=names,
    )
    _, orders_zs, forest_zs = lift_read_prefix(
        cores_zs, read_indices, tables, space["sim_func"],
        stats=None, cfg=car_zs_cfg, schemas=TOOLS, names=names,
    )

    # 与 30 个真实车辆业务子系统（按技能前缀划分，如 navigation / climate / lights / ev / windows）的语义纯度对齐
    def subsystem_of(skill_name):
        if skill_name.startswith("navigation") or skill_name == "poi-search":
            return "navigation"
        if skill_name.startswith("climate"):
            return "climate"
        if "light" in skill_name:
            return "lights"
        if skill_name.startswith("ev-"):
            return "ev"
        if skill_name in ("sunroof", "sunshade", "trunk-door", "windows-open-and-position"):
            return "body_openings"
        return "communication_info"

    tool_subsystems = {nm: set() for nm in names}
    for sk, tset in LINKS.items():
        sub = subsystem_of(sk)
        for tn in tset:
            if tn in tool_subsystems:
                tool_subsystems[tn].add(sub)

    def subsystem_purity(cores):
        # 对于包含 >=2 个已声明工具的核心，衡量所有工具是否共享同一个真实车辆子系统
        aligned = total = 0
        for c in cores:
            declared = [tool_subsystems[names[i]] for i in c if tool_subsystems[names[i]]]
            if len(declared) < 2:
                continue
            total += 1
            if set.intersection(*declared):
                aligned += 1
        return float(aligned / total) if total else 1.0

    # 准备 700 留出任务回放序列
    y_te = np.array([t for seq in test_seqs for t in seq], dtype=int)
    ep_te = np.array([ei for ei, seq in enumerate(test_seqs) for _ in seq], dtype=int)
    p_te = np.zeros((len(y_te), n), dtype=np.float64)
    p_te[np.arange(len(y_te)), y_te] = 1.0

    # 加载已有 scoped 70 工具方案作为强基线（在同一无编号前缀壳下公平复算）
    sc_car = read(ROOT.parent / "scoped" / "car" / "dev.json")["groups"]
    sc_cores = [tuple(idx_map[x] for x in g["owned"]) for g in sc_car]
    sc_orders = {a: [idx_map[x] for x in g["tools"]] for a, g in enumerate(sc_car)}

    flat_dev = {
        a: [i for i in orders_dev[a] if i in cores_dev[a]]
           + [i for i in orders_dev[a] if i not in cores_dev[a]]
        for a in range(len(cores_dev))
    }
    core_only_orders = {a: list(c) for a, c in enumerate(cores_dev)}

    arms = {}
    for key, crs, ords, rmode in (
        ("scoped_car_dev", sc_cores, sc_orders, "owner_only"),
        ("subagent_zero_trace", cores_zs, orders_zs, "owner_sticky"),
        ("subagent_core_only", cores_dev, core_only_orders, "owner_only"),
        ("subagent_flat_order", cores_dev, flat_dev, "owner_sticky"),
        ("subagent_full", cores_dev, orders_dev, "owner_sticky"),
    ):
        _, lids, dist = certify_prefix_layouts(ords, tables, car_cfg.budget)
        ev = simulate_routing(ords, crs, lids, dist, y_te, ep_te, p_te, mode=rmode)
        coh = compute_cohesion_metrics(crs, ords, space["sim_key"], space["sim_pol"], space["sim_func"], read_mask)
        arms[key] = dict(
            leaves=len(crs),
            copies=int(sum(len(ords[a]) - len(crs[a]) for a in range(len(crs)))),
            fresh_per_ep=ev["fresh_per_ep"],
            fresh_per_call=ev["fresh_per_call"],
            switches=ev["switches"],
            zero_switch_rate=ev["zero_switch_rate"],
            switch_lcp_ratio=ev["switch_lcp_ratio"],
            mean_width=ev["mean_width"],
            core_intra_key_cos=coh["core_intra_key_cos"],
            core_intra_pol_cos=coh["core_intra_pol_cos"],
            latent_silhouette=coh["latent_silhouette"],
            rw_mixed_cores=coh["rw_mixed_cores"],
            subsystem_purity=subsystem_purity(crs),
            peak_tokens=max(len(x) for x in lids),
        )

    # 整理展示前 15 个最典型的多工具功能 Subagent（供可视化与报告审阅）
    agents_summary = []
    for a, c in enumerate(cores_dev):
        c_set = set(c)
        shared = [names[i] for i in orders_dev[a] if i not in c_set]
        own = [names[i] for i in orders_dev[a] if i in c_set]
        subs = sorted(set().union(*(tool_subsystems[names[i]] for i in c)))
        agents_summary.append(dict(
            id=a,
            owned=own,
            shared_prefix=shared,
            order=[names[i] for i in orders_dev[a]],
            subsystems=subs,
            has_write=any(not read_mask[i] for i in c),
        ))

    report = dict(
        domain="car",
        tools=n,
        read_tools=len(read_tools),
        dev_tasks=len(dev_seqs),
        test_tasks=len(test_seqs),
        test_calls=len(y_te),
        seconds=round(perf_counter() - t0, 3),
        proof_dev=proof_dev,
        proof_zs=proof_zs,
        arms=arms,
        agents=agents_summary,
    )
    write(OUT / "car.json", report)
    return report


class SubagentRouter:
    """面向双塔隐空间编排器的 Subagent 级在线路由接口（可直接衔接 latent_infer.Router）。"""

    def __init__(self, domain, fold=0, preset="balanced", use_trace=True, stay_delta=0.10):
        self.domain = domain
        self.fold = fold
        self.stay_delta = stay_delta
        self.built = construct_subagents(domain, fold, PRESETS[preset], use_trace=use_trace)
        self.K = len(self.built["cores"])
        self.names = self.built["names"]
        self.n_tools = len(self.names)
        self.owner = {}
        self.vis_mat = np.zeros((self.K, self.n_tools), dtype=bool)
        for a, c in enumerate(self.built["cores"]):
            for t in c:
                self.owner[t] = a
            self.vis_mat[a, self.built["orders"][a]] = True

    def route_from_tool_logits(self, tool_logits, resident_agent=-1, required_ids=None, focus=True):
        """根据双塔输出的工具打分向量路由到最优 Subagent，并计算精确物理 KV 复用长度。"""
        p = softmax(np.asarray(tool_logits, dtype=np.float64).ravel())
        t_hat = int(p.argmax())
        own_a = self.owner[t_hat]
        vis_prob = p @ self.vis_mat.T

        if (resident_agent >= 0 and self.vis_mat[resident_agent, t_hat]
                and (vis_prob[own_a] - vis_prob[resident_agent]) <= self.stay_delta):
            chosen = int(resident_agent)
            reused_resident = True
        else:
            chosen = int(own_a)
            reused_resident = False

        order = list(self.built["orders"][chosen])
        expanded = False
        if required_ids is not None and not focus:
            missing = [int(t) for t in required_ids if int(t) not in order]
            if missing:
                order = order + sorted(missing)
                expanded = True

        prev_ids = self.built["leaf_ids"][resident_agent] if resident_agent >= 0 else []
        if not expanded:
            cur_ids = self.built["leaf_ids"][chosen]
            prefix_text = self.built["prefixes"][chosen]
        else:
            tb = self.built["tables"]
            cur_ids = tb["root_ids"] + [x for t in order for x in tb["tool_ids"][t]] + tb["close_ids"]
            prefix_text = tb["root_text"] + "".join(tb["tool_texts"][t] for t in order) + tb["close_text"]

        lcp = lcp_ids(prev_ids, cur_ids) if prev_ids else 0
        return dict(
            agent_id=chosen,
            top_tool=self.names[t_hat],
            reused_resident=reused_resident,
            expanded_conformal=expanded,
            tools=[self.names[t] for t in order],
            owned=self.built["agents"][chosen]["owned"],
            shared_prefix=self.built["agents"][chosen]["shared_prefix"],
            top_policy_section=self.built["agents"][chosen]["top_policy_section"],
            static_tokens=len(cur_ids),
            retained_kv_tokens=int(lcp),
            fresh_static_tokens=int(len(cur_ids) - lcp),
            prefix_text=prefix_text,
            execution_authorized=False,
        )

    def route_from_query_vector(self, q_prime):
        """零查表开放集路由：直接用双塔 96 维查询向量 q' 点积各 Subagent 原型键 e_a。"""
        q = np.asarray(q_prime, dtype=np.float64).ravel()
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        scores = 12.0 * (self.built["E_core"] @ q)
        chosen = int(scores.argmax())
        return dict(
            agent_id=chosen,
            scores=scores.tolist(),
            owned=self.built["agents"][chosen]["owned"],
            shared_prefix=self.built["agents"][chosen]["shared_prefix"],
            tools=self.built["agents"][chosen]["order"],
            execution_authorized=False,
        )


def print_tree(built):
    """在终端以可读树形打印构造出的 Subagent 功能结构与共享前缀。"""
    print(f"\n=== {built['domain'].upper()} (fold={built['fold']}, trace={built['use_trace']}, "
          f"leaves={len(built['agents'])}, {built['seconds']}s) ===")
    coh = built["cohesion"]
    print(f"功能内聚: core_key_cos={coh['core_intra_key_cos']:+.3f} | "
          f"core_pol_cos={coh['core_intra_pol_cos']:+.3f} | "
          f"silhouette={coh['latent_silhouette']:+.3f} | "
          f"负相关对={coh['neg_key_pairs']}/{coh['total_intra_pairs']} | "
          f"读写混核={coh['rw_mixed_cores']}")
    for a in built["agents"]:
        role_tag = "写/业务" if a["has_write"] else "只读/辅助"
        print(f"  [Subagent {a['id']}] ({role_tag}, {a['tokens']} tok, key_cos={a['core_key_cos']:+.3f}, 主规则: {a['top_policy_section']})")
        print(f"     ├─ 共享前缀只读: {a['shared_prefix']}")
        print(f"     └─ 专属功能核心: {a['owned']}")


def main():
    parser = argparse.ArgumentParser(description="双塔隐空间功能内聚与前缀复用子智能体构造器")
    parser.add_argument("--eval", action="store_true", help="运行三域完整对照与消融实验")
    parser.add_argument("--inspect", choices=["retail", "airline", "car"], help="打印指定域构造出的 Subagent 结构")
    parser.add_argument("--preset", choices=list(PRESETS), default="balanced", help="构造档位")
    parser.add_argument("--fold", type=int, default=0, help="检验折编号 (0-4)")
    parser.add_argument("--zero-trace", action="store_true", help="零样本无轨迹模式")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.inspect:
        if args.inspect == "car":
            rep = evaluate_car_domain()
            print(json.dumps(rep["arms"], indent=2, ensure_ascii=False))
        else:
            built = construct_subagents(args.inspect, args.fold, PRESETS[args.preset], use_trace=not args.zero_trace)
            print_tree(built)
        return

    if args.eval:
        full_summary = {}
        for d in DOMAINS:
            print(f"\n正在评测 {d}（5 折严格用户隔离）...", flush=True)
            rep = evaluate_tau_domain(d)
            full_summary[d] = rep
            print(f"[{d}] 内聚度对比:")
            for arm, c in rep["cohesion"].items():
                print(f"  {arm:20s}: key_cos={c['core_intra_key_cos']:+.3f} | pol_cos={c['core_intra_pol_cos']:+.3f} | "
                      f"sil={c['latent_silhouette']:+.3f} | neg_pairs={c['neg_key_pairs']:.1f} | rw_mix={c['rw_mixed_cores']:.1f}")
            print(f"[{d}] 原型直连路由 q'@e_a:", {k: round(v["coverage"], 4) for k, v in rep["prototype_routing"].items()})
            for bk in ("stream", "stream_fusion"):
                print(f"[{d} / {bk}] 5 折汇总:")
                for arm, m in rep["backends"][bk]["arms"].items():
                    print(f"  {arm:24s}: cov={m['coverage']:.4f} (probe {m['probe_hits']}/{m['probe_n']}) | "
                          f"fresh/ep={m['fresh_per_ep']:7.1f} | 0-sw={m['zero_switch_rate']:.3f} | "
                          f"lcp={m['switch_lcp_ratio']:.3f} | w={m['mean_width']:.2f}")

        print("\n正在评测 car（70 工具，300 开发 / 700 留出任务）...", flush=True)
        car_rep = evaluate_car_domain()
        full_summary["car"] = car_rep
        print("[car 70 工具] 留出 700 任务 (6,323 步) 汇总:")
        for arm, m in car_rep["arms"].items():
            print(f"  {arm:22s}: leaves={m['leaves']:2d} | fresh/ep={m['fresh_per_ep']:7.1f} | "
                  f"lcp={m['switch_lcp_ratio']:.3f} | key_cos={m['core_intra_key_cos']:+.3f} | "
                  f"purity={m['subsystem_purity']:.3f} | w={m['mean_width']:.2f}")

        write(OUT / "summary.json", dict(
            domains=list(full_summary.keys()),
            retail_backends=full_summary["retail"]["backends"],
            airline_backends=full_summary["airline"]["backends"],
            retail_cohesion=full_summary["retail"]["cohesion"],
            airline_cohesion=full_summary["airline"]["cohesion"],
            retail_proto=full_summary["retail"]["prototype_routing"],
            airline_proto=full_summary["airline"]["prototype_routing"],
            car_arms=car_rep["arms"],
        ))
        print(f"\n全部实验结果已保存至 {OUT}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()

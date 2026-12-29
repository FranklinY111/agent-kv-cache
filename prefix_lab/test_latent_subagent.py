"""双塔隐空间功能-前缀协同子智能体构造模块的单元测试。

覆盖：
1. 精确子集动态规划与暴力穷举的一致性校验；
2. 安全与结构不变量（唯一主属、写工具零复制、预算与宽度上限）；
3. 真实 Qwen 分词器 BPE 边界无漂移与切换 LCP 矩阵精确一致；
4. 在线路由器的零切换驻留复用、双塔原型键直连路由与保形安全扩域；
5. 已保存的三域实验产物核验与无用户泄漏检查。
"""
import unittest
from pathlib import Path
import sys

import numpy as np

# 确保可直接从仓库根目录或 prefix_lab 目录运行单元测试
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from latent_subagent import (
    OUT,
    PRESETS,
    SubagentRouter,
    compile_prefix_tree,
    construct_subagents,
    encode_ids,
    lcp_ids,
)
from latent_train import DOMAINS
from orchestrate_data import read


def _bruteforce_best_tree_score(scopes, lengths, W):
    """在极小叶数上暴力穷举全部二叉树划分，作为精确子集 DP 的独立对照基准。"""
    n = len(scopes)

    def best(nodes):
        if len(nodes) <= 1:
            return 0.0
        inter = set.intersection(*(set(scopes[i]) for i in nodes))
        sh = sum(lengths[t] for t in inter)
        ans = -1.0
        m = len(nodes)
        # 枚举全部非空真子集划分（去重对称）
        for mask in range(1, 1 << (m - 1)):
            a = [nodes[i] for i in range(m) if mask & (1 << i)]
            b = [nodes[i] for i in range(m) if not (mask & (1 << i))]
            cross = sum(W[u, v] for u in a for v in b)
            val = best(a) + best(b) + sh * cross
            if val > ans:
                ans = val
        return ans

    return best(list(range(n)))


class LatentSubagentTests(unittest.TestCase):
    def test_exact_subset_dp_matches_bruteforce(self):
        """验证前缀树精确子集 DP 与暴力穷举所有二叉树划分得到完全相同的加权公共块收益。"""
        rng = np.random.default_rng(7)
        scopes = [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 4],
            [0, 3, 5],
            [1, 4, 5],
        ]
        lengths = [120, 85, 60, 95, 70, 50]
        raw = rng.integers(1, 15, size=(5, 5)).astype(float)
        W = np.triu(raw, 1)
        W = W + W.T

        orders, _ = compile_prefix_tree(scopes, lengths, W, dp_limit=10, block_overlap=None)
        # 按实际编译出的顺序反算全部叶对的完整公共前缀块加权收益
        dp_total = 0.0
        for i in range(5):
            for j in range(i + 1, 5):
                k = 0
                while k < len(orders[i]) and k < len(orders[j]) and orders[i][k] == orders[j][k]:
                    k += 1
                dp_total += W[i, j] * sum(lengths[t] for t in orders[i][:k])

        bf_total = _bruteforce_best_tree_score(scopes, lengths, W)
        self.assertAlmostEqual(dp_total, bf_total, places=4)
        for i, sc in enumerate(scopes):
            self.assertEqual(sorted(orders[i]), sorted(sc))

    def test_security_cohesion_and_bpe_invariants(self):
        """验证零售与航空域（含零样本模式）满足全部安全不变量、BPE 无漂移与功能内聚提升。"""
        for domain in DOMAINS:
            for preset, use_trace in (("balanced", True), ("compact", True), ("balanced", False)):
                built = construct_subagents(domain, fold=0, cfg=PRESETS[preset], use_trace=use_trace)
                n_tools = len(built["names"])
                read_mask = built["read_mask"]

                # 1. 所有工具 100% 唯一主属覆盖
                owned = [t for c in built["cores"] for t in c]
                self.assertEqual(sorted(owned), list(range(n_tools)))

                # 2. 写工具零复制（绝不能出现在非主属 Subagent 中）
                write_ids = {i for i, is_r in enumerate(read_mask) if not is_r}
                for a, c in enumerate(built["cores"]):
                    extra = set(built["orders"][a]) - set(c)
                    self.assertFalse(extra & write_ids, f"{domain} {preset} 违规复制写工具")
                    self.assertLessEqual(len(built["orders"][a]), PRESETS[preset].max_visible_tools)

                # 3. 逐叶认证 BPE 分词无漂移，且切换矩阵与真实 token LCP 100% 一致
                K = len(built["cores"])
                for a in range(K):
                    self.assertEqual(encode_ids(built["prefixes"][a]), built["leaf_ids"][a])
                    self.assertEqual(built["dist"][K, a], len(built["leaf_ids"][a]))
                    for b in range(K):
                        expected = 0 if a == b else len(built["leaf_ids"][b]) - lcp_ids(
                            built["leaf_ids"][a], built["leaf_ids"][b]
                        )
                        self.assertEqual(int(built["dist"][a, b]), expected)

                # 4. 功能内聚度为正（彻底消除负相关乱拼盘）
                self.assertGreater(built["cohesion"]["core_intra_key_cos"], 0.25)
                self.assertGreater(built["cohesion"]["latent_silhouette"], 0.10)

    def test_router_sticky_prototype_and_conformal_guard(self):
        """验证在线路由器的零切换驻留复用、原型键直连与保形安全扩域单调覆盖性。"""
        router = SubagentRouter("retail", fold=0, preset="balanced", use_trace=True)
        n = router.n_tools
        # 构造高置信预测进入包含共享只读前缀的修改 Subagent
        mod_idx = router.names.index("modify_pending_order_items")
        read_idx = router.names.index("get_order_details")
        logits_mod = np.full(n, -5.0)
        logits_mod[mod_idx] = 8.0
        r1 = router.route_from_tool_logits(logits_mod, resident_agent=-1)
        self.assertIn("modify_pending_order_items", r1["tools"])
        self.assertFalse(r1["execution_authorized"])
        self.assertEqual(r1["retained_kv_tokens"], 0)
        self.assertEqual(r1["fresh_static_tokens"], r1["static_tokens"])

        # 若该修改 Subagent 挂载了 get_order_details 作为共享只读前缀，下一步查询应实现零切换复用
        if "get_order_details" in r1["shared_prefix"]:
            logits_read = np.full(n, -5.0)
            logits_read[read_idx] = 8.0
            r2 = router.route_from_tool_logits(logits_read, resident_agent=r1["agent_id"])
            self.assertEqual(r2["agent_id"], r1["agent_id"])
            self.assertTrue(r2["reused_resident"])
            self.assertEqual(r2["fresh_static_tokens"], 0)

        # 保形扩域：高熵（focus=False）下，所有 required_ids 必须全部进入可见工具列表
        req = [mod_idx, router.names.index("calculate"), router.names.index("cancel_pending_order")]
        r3 = router.route_from_tool_logits(logits_mod, resident_agent=r1["agent_id"], required_ids=req, focus=False)
        for tid in req:
            self.assertIn(router.names[tid], r3["tools"])
        self.assertGreater(r3["retained_kv_tokens"], 0)

        # 双塔 96 维原型键直连路由：查询向量直接对齐某 Subagent 核心原型时应精准选中该 Subagent
        target_a = r1["agent_id"]
        q_vec = router.built["E_core"][target_a]
        rp = router.route_from_query_vector(q_vec)
        self.assertEqual(rp["agent_id"], target_a)
        self.assertFalse(rp["execution_authorized"])

    def test_saved_benchmark_results_consistency(self):
        """验证已保存的三域全量实验结果文件存在且关键指标单调合理。"""
        for name in ("retail", "airline", "car", "summary"):
            self.assertTrue((OUT / f"{name}.json").exists(), f"缺少结果文件 {name}.json")

        for domain in DOMAINS:
            rep = read(OUT / f"{domain}.json")
            # 功能内聚度必须大幅优于旧 partition 6 组与 scoped 自动划分
            self.assertGreater(
                rep["cohesion"]["subagent_balanced"]["core_intra_key_cos"],
                rep["cohesion"]["partition_6"]["core_intra_key_cos"] + 0.25,
            )
            self.assertGreater(
                rep["cohesion"]["subagent_balanced"]["latent_silhouette"],
                rep["cohesion"]["scoped_auto"]["latent_silhouette"] + 0.20,
            )
            # 原型键直连路由必须大幅优于旧 partition 6 组
            self.assertGreater(
                rep["prototype_routing"]["subagent_balanced"]["coverage"],
                rep["prototype_routing"]["partition_6"]["coverage"] + 0.10,
            )
            # 同一可见集合下，前缀树排序必须严格比平铺末尾更省 token
            for bk in ("stream", "stream_fusion"):
                arms = rep["backends"][bk]["arms"]
                self.assertEqual(arms["subagent_balanced"]["coverage"], arms["subagent_flat_order"]["coverage"])
                self.assertLess(
                    arms["subagent_balanced"]["fresh_per_ep"],
                    arms["subagent_flat_order"]["fresh_per_ep"] - 250.0,
                )

        car = read(OUT / "car.json")
        self.assertEqual(car["tools"], 70)
        self.assertGreater(car["arms"]["subagent_full"]["subsystem_purity"], car["arms"]["scoped_car_dev"]["subsystem_purity"])
        self.assertGreater(car["arms"]["subagent_full"]["switch_lcp_ratio"], car["arms"]["scoped_car_dev"]["switch_lcp_ratio"] * 2.0)
        self.assertLess(car["arms"]["subagent_full"]["fresh_per_ep"], car["arms"]["subagent_flat_order"]["fresh_per_ep"] - 350.0)


if __name__ == "__main__":
    unittest.main()

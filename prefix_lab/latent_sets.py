"""User-split conformal menus and train-only entropy gates for recorded tool steps.

Run after latent probe fitting and hardware calibration. This is single-slot replay
on an oracle call schedule. Neither candidate coverage nor selective precision is
an estimate of end-to-end task success.
"""
import argparse
import math
from functools import lru_cache
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.special import log_softmax

from orchestrate_data import ROOT, DOMAINS, read, write
from scoped_plan import catalog, lcp, tokenizer
from partition_tau import INPUT, inventory


HOME = ROOT / "latent"
OUT = HOME / "sets"
SEED = 42


def representatives(users, seed=SEED):
    """Draw one uniform call within each distinct user, independent of scores."""
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero(users == u)) for u in np.unique(users)],
                    dtype=int)


def calibrate(scores, users, alpha, seed=SEED):
    """Split conformal upper order statistic with an extra +inf atom.

    The two thresholds target one uniformly drawn call and all observed calls
    of a new user respectively. Their guarantees require user exchangeability.
    """
    if not 0 < alpha < 1 or len(scores) != len(users) or not np.isfinite(scores).all():
        raise ValueError("Bad calibration data")
    chosen = representatives(users, seed)
    n = len(chosen)
    k = math.ceil((n + 1) * (1 - alpha))

    def cutoff(v):
        return float(np.partition(v, k - 1)[k - 1]) if k <= n else None

    worst = [scores[users == u].max() for u in np.unique(users)]
    return dict(users=n, rank=k, rank_fallback=k > n, threshold=cutoff(scores[chosen]),
                group_threshold=cutoff(worst))


def sets(scores, threshold):
    return np.ones_like(scores, bool) if threshold is None else scores <= threshold


def weighted_threshold(scores, users, alpha):
    """Each calibration user supplies total mass one, plus one at infinity.

    The random test unit is a uniform call of a new exchangeable user. Use
    integer masses to avoid rounding errors on the upper quantile boundary.
    """
    _, inv, counts = np.unique(users, return_inverse=True, return_counts=True)
    scale = math.lcm(*counts.tolist())
    target = math.ceil((1 - Fraction(str(alpha))) * (len(counts) + 1) * scale)
    weights = [scale // int(n) for n in counts]
    for i in np.argsort(scores):
        target -= weights[inv[i]]
        if target <= 0:
            return float(scores[i])
    return None


def probabilities(logits, temperature):
    scores = -log_softmax(logits / temperature, axis=1)
    p = np.exp(-scores)
    h = np.sum(p * scores, axis=1) / np.log(p.shape[1])
    return scores, np.clip(h, 0, 1)


def train_temperature(logits, y):
    def objective(t):
        return float(-log_softmax(logits / np.exp(t), axis=1)[np.arange(len(y)), y].mean())

    fitted = minimize_scalar(objective, bounds=(-4, 4), method="bounded")
    if not fitted.success:
        raise RuntimeError("Temperature fit failed")
    return float(np.exp(fitted.x))


def required(scores, threshold):
    mask = sets(scores, threshold)
    mask[np.arange(len(mask)), scores.argmin(axis=1)] = True
    return [tuple(row.nonzero()[0].tolist()) for row in mask]


class Prefix:
    """Full policy, JSON schema lines and a fixed delimiter, all tokenized.

    Equal tool blocks can be matched greedily. At the first different block
    only the common leading tokens of that block can contribute to the LCP.
    """
    def __init__(self, cat, price, budget):
        self.budget = budget
        self.slope = price["ms_per_new_token"]
        self.switch = price["switch_ms"]
        self.base_ms = price["intercept_ms"] + 32 * self.slope
        if min(self.slope, self.switch) < 0:
            raise ValueError("Expected nonnegative hardware prices")
        self.cat = cat
        root = cat.open + cat.middle
        texts = [*cat.tool, cat.close]
        encode = lambda s: tokenizer().encode(s, add_special_tokens=False).ids
        blocks = [encode(s) for s in texts]
        self.base = len(encode(root)) + len(blocks[-1])
        self.weights = list(map(len, blocks))
        self.overlap = [[lcp(a, b) for b in blocks] for a in blocks]
        # The fast block-level LCP calculation needs exact token boundaries,
        # and no complete block may be a prefix of a different block.
        for i, a in enumerate(blocks):
            for j, b in enumerate(blocks):
                if i != j and self.overlap[i][j] >= min(len(a), len(b)):
                    raise ValueError("Non-unique block boundary")
                if i < len(cat.tool) and encode(texts[i] + texts[j]) != a + b:
                    raise ValueError("Schema boundary retokenized")
            if encode(root + texts[i]) != encode(root) + a:
                raise ValueError("Policy boundary retokenized")
        self.transition = lru_cache(maxsize=65536)(self._transition)

    def size(self, order):
        return self.base + sum(self.weights[i] for i in order)

    def order(self, resident, need):
        # Match every admissible leading tool, then maximize partial block LCP.
        i = 0
        while i < len(resident) and resident[i] in need:
            i += 1
        rest = [v for v in need if v not in resident[:i]]
        if resident and rest:
            scores = self.overlap[resident[i] if i < len(resident) else -1]
            best = max(rest, key=scores.__getitem__)
            rest.remove(best)
            rest.insert(0, best)
        return resident[:i] + tuple(rest)

    def fresh(self, old, new):
        if not old:
            return self.size(new)
        if old == new:
            return 0
        i = lcp(old, new)
        shared = self.overlap[old[i] if i < len(old) else -1][new[i] if i < len(new) else -1]
        return sum(self.weights[j] for j in new[i:]) + self.weights[-1] - shared

    def _transition(self, old, need, focus, sort_only):
        if focus and set(need).issubset(old) and self.size(old) <= self.budget:
            new = old
        else:
            new = need if sort_only else self.order(old, need)
        size = self.size(new)
        fresh = self.fresh(old, new)
        switched = bool(old and new != old)
        return new, size, fresh, switched

    def replay(self, menus, episodes, focus, sort_only=False):
        """Sequential decisions use only the resident slot and current input.

        A required menu over budget is explicitly sent to expanded context.
        Charge its full size and flush the local slot instead of deleting tools.
        """
        old = ()
        orders, rows = [], []
        for i, (need, f) in enumerate(zip(menus, focus, strict=True)):
            if i and episodes[i] != episodes[i - 1]:
                old = ()
            new, size, fresh, changed = self.transition(old, need, bool(f), sort_only)
            overflow = size > self.budget
            if overflow:
                fresh = size
            rows.append((size, fresh, changed, overflow, len(new) > len(need), not old))
            orders.append(new)
            old = () if overflow else new
        size, fresh, switch, overflow, extra, cold = np.asarray(rows, dtype=int).T
        cost = self.base_ms + self.slope * fresh + self.switch * switch
        return orders, dict(tokens=size, fresh=fresh, switched=switch, over_budget=overflow,
                            retained_extra=extra, cold=cold, modeled_prompt_ms=cost)


def choose_gate(cost, risk, rate):
    """Fit a price for empirical selective error on a finite threshold grid.

    The dual bounds the best randomized policy. Deployment uses a feasible
    deterministic grid point so report its additional cost separately.
    """
    cost, risk = np.asarray(cost), np.asarray(risk)
    lp = linprog(cost, A_ub=risk[None, :], b_ub=[0.],
                 A_eq=np.ones((1, len(cost))), b_eq=[1.], method="highs")
    if not lp.success:
        raise RuntimeError(lp.message)
    price = max(0., float(-lp.ineqlin.marginals[0]))
    bound = float(np.min(cost + price * risk))
    if abs(lp.fun - bound) > 1e-6:
        raise RuntimeError("Gate dual did not close")
    chosen = min(np.flatnonzero(risk <= 1e-12), key=lambda i: (cost[i], -rate[i]))
    return int(chosen), dict(price_ms=price, mixture_ms=float(lp.fun), lower_bound_ms=bound,
                             deterministic_gap_ms=float(cost[chosen] - bound))


def train_gate(scores, entropy, y, episodes, alpha, prefix):
    # A training-only proxy for the conformal cutoff, discarded before calibration.
    proxy = float(np.quantile(scores[np.arange(len(y)), y], 1 - alpha, method="higher"))
    menus = required(scores, proxy)
    grid = np.unique(np.r_[-1., np.quantile(entropy, np.linspace(0, 1, 33)), 1.])
    err = scores.argmin(axis=1) != y
    costs, risks, rates = [], [], []
    for t in grid:
        f = entropy <= t
        _, trace = prefix.replay(menus, episodes, f)
        costs.append(float(trace["modeled_prompt_ms"].mean()))
        risks.append(float(np.mean(f * (err - alpha))))
        rates.append(float(f.mean()))
    idx, info = choose_gate(costs, risks, rates)
    return dict(threshold=float(grid[idx]), index=idx, proxy=proxy, grid=grid.tolist(),
                cost_ms=costs, constraint=risks, focus_rate=rates, dual=info)


def group_metrics(hit, users, draw):
    values = np.array([hit[users == u].mean() for u in np.unique(users)])
    return dict(all_calls=float(hit.mean()), equal_user=float(values.mean()),
                sampled_hits=int(hit[draw].sum()), sampled_users=len(draw),
                sampled_coverage=float(hit[draw].mean()), simultaneous=float((values == 1).mean()))


def metrics(data, y, users, draw):
    def accuracy(flag):
        return float((data["pred"][flag] == y[flag]).mean()) if flag.any() else None

    info = dict(calls=len(y), users=int(len(draw)), top1=float((data["pred"] == y).mean()))
    for key in ("raw_mask", "required", "mask", "group_mask"):
        mask = data[key]
        hits = mask[np.arange(len(y)), y]
        width = mask.sum(axis=1)
        info[key] = dict(**group_metrics(hits, users, draw), width=float(width.mean()),
                         width_user=float(width[draw].mean()), full=int(mask.all(axis=1).sum()),
                         empty=int((width == 0).sum()))
    for name, select in (("focus", data["focus"]), ("review", ~data["focus"])):
        info[name] = dict(count=int(select.sum()), top1=accuracy(select))
    for k in ("rank_fallback", "over_budget", "retained_extra", "cold", "switched"):
        info[k] = int(data[k].sum())
    for k in ("tokens", "fresh", "modeled_prompt_ms", "sorted_fresh", "sorted_ms",
              "aligned_fresh", "aligned_ms", "nll", "raw_nll"):
        info[k] = float(data[k].mean())
    info["would_exceed_2560"] = int(np.sum(data["tokens"] > 2560))
    return info


def predict(prefix, scores, entropy, episodes, cutoff, threshold):
    """No gold labels or unseen steps enter individual routing decisions."""
    top = scores.argmin(axis=1)
    two = np.sort(scores, axis=1)[:, :2]
    raw = sets(scores, cutoff["threshold"])
    mandatory = raw.copy()
    mandatory[np.arange(len(top)), top] = True
    menus = [tuple(row.nonzero()[0].tolist()) for row in mandatory]
    focus = entropy <= threshold
    off = np.zeros_like(focus)
    _, sorted_only = prefix.replay(menus, episodes, off, sort_only=True)
    _, aligned = prefix.replay(menus, episodes, off)
    orders, trace = prefix.replay(menus, episodes, focus)
    order = np.full(scores.shape, -1, dtype=np.int16)
    mask = np.zeros_like(raw)
    for i, row in enumerate(orders):
        order[i, :len(row)] = row
        mask[i, list(row)] = True
    if (mandatory & ~mask).any():
        raise RuntimeError("Routing dropped a required tool")
    return dict(mask=mask, order=order, focus=focus, pred=top, entropy=entropy,
                margin=np.exp(-two[:, 0]) - np.exp(-two[:, 1]),
                raw_mask=raw, required=mandatory, group_mask=sets(scores, cutoff["group_threshold"]),
                rank_fallback=np.full(len(top), cutoff["rank_fallback"]),
                sorted_fresh=sorted_only["fresh"], sorted_ms=sorted_only["modeled_prompt_ms"],
                aligned_fresh=aligned["fresh"], aligned_ms=aligned["modeled_prompt_ms"], **trace)


def splits(steps, fold, f, cal_folds=1):
    y, user = steps["y"], steps["user"]
    idxs, seen, labels = [], set(), steps["fold"]
    if cal_folds not in (1, 2):
        raise ValueError("Expected one or two calibration folds")
    cal = {(f+i+1) % 5 for i in range(cal_folds)}
    for part, allowed in (("train", set(range(5)) - {f} - cal),
                          ("cal", cal), ("test", {f})):
        ids = fold[part]
        if (ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(y))
                or len(ids) != len(np.unique(ids)) or not set(labels[ids]) <= allowed
                or seen.intersection(user[ids])):
            raise ValueError(f"Invalid user split for {part}")
        seen.update(user[ids])
        ids = np.sort(ids[y[ids] >= 0])
        if not len(ids):
            raise ValueError(f"No tool calls in {part}")
        idxs.append(ids)
    return idxs


def evaluate(fold, steps, prefix, f, cal_folds=1, weighted=False):
    tr, cal, test = splits(steps, fold, f, cal_folds)
    y, user, episodes = steps["y"], steps["user"], steps["episode"]
    oof = np.asarray(fold["oof_tool"][tr], dtype=float)
    logits = np.asarray(fold["tool"], dtype=float)
    if (logits.shape != (len(y), len(steps["names"])) or oof.shape != (len(tr), logits.shape[1])
            or not np.isfinite(oof).all() or not np.isfinite(logits[np.r_[cal, test]]).all()):
        raise ValueError("Invalid logit shape or values")
    temp = train_temperature(oof, y[tr])
    fit, h_fit = probabilities(oof, temp)
    test_scores, h_test = probabilities(logits[test], temp)
    cal_scores = probabilities(logits[cal], temp)[0][np.arange(len(cal)), y[cal]]
    draw = representatives(user[test], SEED + 2 * f + 1)
    out, report = {}, dict(temperature=temp, n_train=len(tr), n_cal=len(cal), n_test=len(test))
    for alpha, suffix in ((.10, ""), (.20, "80")):
        gate = train_gate(fit, h_fit, y[tr], episodes[tr], alpha, prefix)
        cutoff = calibrate(cal_scores, user[cal], alpha, SEED + 2 * f)
        if weighted:
            cutoff["threshold"] = weighted_threshold(cal_scores, user[cal], alpha)
        data = predict(prefix, test_scores, h_test, episodes[test], cutoff, gate["threshold"])
        gold = (np.arange(len(test)), y[test])
        data["nll"] = test_scores[gold]
        data["raw_nll"] = -log_softmax(logits[test], axis=1)[gold]
        report[suffix or "90"] = dict(gate=gate, calibration=cutoff, metrics=metrics(
            data, y[test], user[test], draw))
        out.update({k + suffix: v for k, v in data.items()})
    out["draw"] = np.isin(np.arange(len(test)), draw)
    return test, out, report


def run(domain, budget=4096, folds=range(5), *, cal_folds=1, output=OUT, weighted=False, source=None):
    if cal_folds != 1 and output.resolve() == OUT.resolve():
        raise ValueError("Use a separate output directory for a different user split")
    if source is not None and output.resolve()==OUT.resolve():
        raise ValueError("Use a separate output directory for alternate scores")
    alternate = source is not None
    source = source if alternate else (HOME / domain if cal_folds == 1 else output)
    with np.load(ROOT / "scoped" / domain / "steps.npz") as archive:
        steps = dict(archive)
    cat = catalog(*inventory(INPUT / domain))
    if cat.names != steps["names"].tolist():
        raise ValueError("Tool IDs differ from those in steps.npz")
    price = read(HOME / "bench" / "report.json")
    prefix = Prefix(cat, price, budget)
    n = len(steps["y"])
    arrays = dict(valid=np.zeros(n, bool))
    report = dict(domain=domain, seed=SEED, budget=budget, cal_folds=cal_folds,
                  exploratory=alternate or cal_folds != 1 or weighted, weighted=weighted, folds={}, pooled={},
                  cost={k: price[k] for k in ("ms_per_new_token", "switch_ms", "intercept_ms")})
    for f in folds:
        with np.load(source / f"fold{f}.npz") as fold:
            idx, data, info = evaluate(fold, steps, prefix, f, cal_folds, weighted)
        if arrays["valid"][idx].any():
            raise ValueError("Repeated test example")
        arrays["valid"][idx] = True
        for key, val in data.items():
            if key not in arrays:
                default = False if val.dtype.kind == "b" else -1
                arrays[key] = np.full((n, *val.shape[1:]), default, dtype=val.dtype)
            arrays[key][idx] = val
        report["folds"][str(f)] = info
        print(domain, f, len(idx), flush=True)
    valid = arrays["valid"]
    draw = np.flatnonzero(arrays["draw"][valid])
    report["all_calls_scored"] = bool((valid == (steps["y"] >= 0)).all())
    for suffix in ("", "80"):
        data = {k: arrays[k + suffix][valid] for k in arrays if k + suffix in arrays}
        summary = metrics(data, steps["y"][valid], steps["user"][valid], draw)
        report["pooled"][suffix or "90"] = summary
        print(domain, suffix or "90", "coverage", summary["mask"], "focus", summary["focus"],
              "modeled ms", summary["modeled_prompt_ms"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    name = domain + ("_weighted" if weighted else "")
    write(output / f"{name}.json", report)
    tmp = output / f"{name}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output / f"{name}.npz")
    return report


def sensitivity(domain, output=OUT, repeats=100):
    """Vary only the calibration draw. Never select a new deployment seed."""
    report = read(output / f"{domain}.json")
    ncal = report.get("cal_folds", 1)
    source = HOME / domain if ncal == 1 else output
    with np.load(ROOT / "scoped" / domain / "steps.npz") as archive:
        steps = dict(archive)
    prefix = Prefix(catalog(*inventory(INPUT / domain)), report["cost"], report["budget"])
    users, y = steps["user"], steps["y"]
    rows = {"90": np.zeros((repeats, 5)), "80": np.zeros((repeats, 5))}
    user_count = 0
    for f in range(5):
        info = report["folds"][str(f)]
        with np.load(source / f"fold{f}.npz") as fold:
            _, cal, test = splits(steps, fold, f, ncal)
            logits = fold["tool"].astype(float)
        scores, h = probabilities(logits[test], info["temperature"])
        gold = probabilities(logits[cal], info["temperature"])[0][np.arange(len(cal)), y[cal]]
        _, inv, sizes = np.unique(users[test], return_inverse=True, return_counts=True)
        user_count += len(sizes)
        for level, alpha in (("90", .1), ("80", .2)):
            threshold = info[level]["gate"]["threshold"]
            for i in range(repeats):
                cutoff = calibrate(gold, users[cal], alpha, [SEED, f, i + 1])
                r = predict(prefix, scores, h, steps["episode"][test], cutoff, threshold)
                hit = r["mask"][np.arange(len(test)), y[test]]
                rows[level][i] += (hit.sum(), np.sum(hit / sizes[inv]), r["mask"].sum(),
                                   r["fresh"].sum(), r["modeled_prompt_ms"].sum())
    result = dict(domain=domain, calibration_folds=ncal, repeats=repeats, seed=SEED,
                  calibration_rng="default_rng([seed, fold, repeat]) with repeat=1..repeats",
                  quantiles=[.05, .5, .95], fixed="logits, folds, gate, all actual test calls")
    n = int((y >= 0).sum())
    keys = ["all_calls", "equal_user", "width", "fresh", "modeled_prompt_ms"]
    for level, table in rows.items():
        values = table / [n, user_count, n, n, n]
        q = np.quantile(values, result["quantiles"], axis=0)
        result[level] = {k: v.tolist() for k, v in zip(keys, q.T)}
    write(output / f"{domain}_sensitivity.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--budget", type=int, default=4096)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--weighted", action="store_true",
                         help="Exploratory calibration giving each user equal total mass")
    choices.add_argument("--sensitivity", action="store_true",
                        help="Repeat calibration draws using saved five-fold fits only")
    args = parser.parse_args()
    for d in args.domains:
        if args.sensitivity:
            sensitivity(d)
        else:
            run(d, args.budget, weighted=args.weighted)

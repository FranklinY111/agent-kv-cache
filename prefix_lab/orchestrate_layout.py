"""Compile six executor groups using transitions and out-of-fold tool probabilities."""
from pathlib import Path
import sys
import numpy as np
try:
    import tokenizers
except ModuleNotFoundError:
    installed = Path.home() / "Desktop/car-bench-main/.venv/Lib/site-packages"
    if (installed / "tokenizers").exists():
        sys.path.append(str(installed))

from partition import Columns, solve, _matrix
from partition_serial import EXTRA, compiled
from partition_tau import INPUT, catalog, inventory

BUDGET, K, MAX_TOOLS = 2560, 6, 4


def statistics(n, y, prev, oof):
    """Rows are destinations. Columns are previous tools or alternative predictions."""
    if (len(y) == 0 or np.any(y < 0) or oof.shape != (len(y), n)
            or not np.allclose(oof.sum(axis=1), 1.) or np.any(oof < 0)):
        raise ValueError("Invalid cross-fitted training records")
    transitions = np.zeros((n, n))
    confusion = np.zeros_like(transitions)
    known = prev >= 0
    np.add.at(transitions, (y[known], prev[known]), 1.)
    np.add.at(confusion, y, oof)
    frequency = np.bincount(y, minlength=n)/len(y)
    return frequency, transitions/len(y), confusion/len(y)


class Planner:
    def __init__(self, domain):
        self.cat = catalog(*inventory(INPUT / domain))
        self.cols = Columns(self.cat, BUDGET-EXTRA)
        keep = np.array([int(m).bit_count() <= MAX_TOOLS for m in self.cols.m])
        self.cols.m = self.cols.m[keep]
        self.cols.size = self.cols.size[keep]
        self.a = _matrix(self.cols.m, self.cols.n)
        self.trunk = compiled(self.cat, self.cat.compile(list(self.cat.ids.values()),
                                                        BUDGET-EXTRA))["trunk"]

    def optimize(self, stats, rho):
        freq, transitions, confusion = stats
        def interior(m):
            return (self.a * (m @ self.a)).sum(axis=0)
        visits = freq @ self.a - interior(transitions)
        risk = confusion.sum(axis=1) @ self.a - interior(confusion)
        suffix = self.cols.size.astype(float) + EXTRA - self.trunk
        costs = (suffix + 512.) * visits + rho*risk
        # One extra group outweighs the whole nonnegative per-call objective.
        bonus = float(max(suffix) + 512 + rho + 1)
        choice, proof = solve(self.cols, costs-bonus, K, price_slots=True)
        if choice is None or len(choice) != K:
            raise ValueError("Required six-way partition infeasible")
        res = compiled(self.cat, self.cat.compile(choice, BUDGET-EXTRA))
        ids = np.searchsorted(self.cols.m, choice)
        proof.update(rho=rho, bonus_per_group=bonus, objective=float(costs[ids].sum()),
                     lower_unshifted=proof["lower"]+K*bonus, expected_entries=float(visits[ids].sum()),
                     expected_soft_error=float(risk[ids].sum()))
        if abs(proof["objective"]-proof["lower_unshifted"]) > 1e-4:
            raise RuntimeError("Integer objective not certified")
        return res, proof

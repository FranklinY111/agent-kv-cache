"""A mode gate and a tool distribution, conditioned only on the visible prefix."""
import numpy as np
from scipy.special import softmax

UNIT = 512.


def layout(plan, names):
    groups = np.array([plan["skill_to_slot"][t] for t in names], dtype=int)
    suffix = np.array([s["tokens"]-plan["trunk"] for s in plan["slots"]], dtype=int)
    return groups, suffix


def regret(plan, names, prev, labels):
    """One erroneous dispatch plus immediate repair relative to direct dispatch.

    Training-only side information. No current labels enter the deployed gate.
    """
    if np.any(labels < 0):
        raise ValueError("Regret is defined on tool steps only")
    g, size = layout(plan, names)
    last = np.where(prev < 0, -1, g[prev])[:, None]
    target = g[labels, None]
    predicted = g[None, :]
    # The one-time common trunk cost cancels, including for a cold start.
    extra = ((last != predicted)*size[predicted] + (predicted != target)*size[target]
             - (last != target)*size[target])
    return (predicted != target).astype(float) + extra/UNIT


def learn(x, y, classes, risk=None):
    """Full-batch regularized softmax. x contains training rows only."""
    import torch
    if len(y) == 0 or min(y) < 0 or max(y) >= classes or x.shape[0] != len(y):
        raise ValueError("Invalid training fold")
    t = torch.as_tensor(y, dtype=torch.long, device=x.device)
    w = torch.zeros((x.shape[1], classes), device=x.device, requires_grad=True)
    b = (torch.bincount(t, minlength=classes).float()+1).log().requires_grad_()
    if risk is not None:
        penalty = torch.as_tensor(risk, dtype=x.dtype, device=x.device)
    opt = torch.optim.Adam([w, b], lr=.12)
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        z = x @ w + b
        loss = torch.nn.functional.cross_entropy(z, t) + w.square().sum()/(16*len(y))
        if risk is not None:
            loss = loss + .5*(z.softmax(1)*penalty).sum(dim=1).mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    return w.detach().cpu().numpy(), b.detach().cpu().numpy()


def probabilities(x, head):
    w, b = head
    return softmax(x @ w + b, axis=1)


def group_probs(tool_p, membership, n):
    return tool_p @ np.eye(n)[membership]


def choose(p, mode, resident, suffix, beta):
    if mode < .5:
        return -1
    score = p - beta*suffix/UNIT
    if resident >= 0:
        score[resident] = p[resident]
    return int(score.argmax())


def advance(resident, choice, suffix, trunk):
    if choice < 0 or choice == resident:
        return resident, 0, 0
    return choice, int(suffix[choice]) + (trunk if resident < 0 else 0), int(resident >= 0)


def predict_path(plan, names, episodes, mode_p, tool_p, beta=0.):
    """No labels allowed. Preserve only predicted branch state within an episode."""
    g, size = layout(plan, names)
    p = group_probs(tool_p, g, len(size))
    pred = np.empty(len(episodes), dtype=np.int32)
    for i, episode in enumerate(episodes):
        if i == 0 or episode != episodes[i-1]:
            resident = -1
        pred[i] = choose(p[i], mode_p[i], resident, size, beta)
        if pred[i] >= 0:
            resident = pred[i]
    return pred


# Additive scores allow paired resampling at the user level.
FIELDS = ("steps", "calls", "replies", "episodes", "mode_ok", "slot_ok", "false_calls",
          "tool_top1", "tool_top3", "missed_call", "route_tokens", "switches",
          "repair_tokens", "repair_switches", "oracle_tokens", "shown", "dispatched",
          "episode_ok", "warm", "slot_wrong")


def score_path(plan, names, episodes, pred, y, tool_p):
    g, size = layout(plan, names)
    trunk = plan["trunk"]
    widths = np.bincount(g, minlength=len(size))
    rank = np.argsort(-tool_p, axis=1, kind="stable")
    metrics = np.zeros((len(y), len(FIELDS)), dtype=np.int64)
    for i, ep in enumerate(episodes):
        start = i == 0 or episodes[i-1] != ep
        end = i+1 == len(y) or episodes[i+1] != ep
        if start:
            predicted = repaired = ideal = -1
            perfect = True
        actual = g[y[i]] if y[i] >= 0 else -1
        choice = pred[i]
        call, dispatch = actual >= 0, choice >= 0
        perfect = perfect and actual == choice
        predicted, cost, switches = advance(predicted, choice, size, trunk)
        repaired, rc, rs = advance(repaired, choice, size, trunk)
        repaired, extra, es = advance(repaired, actual, size, trunk)
        ideal, cold, _ = advance(ideal, actual, size, trunk)
        metrics[i] = (1, call, not call, start, call == dispatch, call and choice == actual,
                      not call and dispatch, y[i] == rank[i, 0], y[i] in rank[i, :3],
                      call and not dispatch, cost, switches, rc + extra, rs + es, cold,
                      widths[choice] if dispatch else 0, dispatch, end and perfect,
                      dispatch and cost == 0, call and dispatch and choice != actual)
    return metrics


def summary(counts):
    a = dict(zip(FIELDS, map(int, counts)))
    def frac(x, base):
        return a[x]/max(1, a[base])
    return dict(**a, mode_accuracy=frac("mode_ok", "steps"),
                step_accuracy=(a["slot_ok"]+a["replies"]-a["false_calls"])/a["steps"],
                call_group_hit=frac("slot_ok", "calls"),
                call_recall=1-frac("missed_call", "calls"), false_call_rate=frac("false_calls", "replies"),
                tool_accuracy_given_call=frac("tool_top1", "calls"),
                top3_given_call=frac("tool_top3", "calls"), all_steps_match=frac("episode_ok", "episodes"),
                kv_per_episode=frac("route_tokens", "episodes"),
                repair_per_episode=frac("repair_tokens", "episodes"),
                oracle_per_episode=frac("oracle_tokens", "episodes"),
                switches_per_episode=frac("switches", "episodes"),
                tools_per_dispatch=frac("shown", "dispatched"), warm_fraction=frac("warm", "dispatched"))

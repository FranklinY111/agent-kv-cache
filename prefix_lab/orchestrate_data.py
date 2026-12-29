"""Causal features for each pre-assistant decision. No tokenizers or model servers."""
from dataclasses import dataclass, field
from collections import defaultdict
from pathlib import Path
import json
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent / "results"
HISTORY = ROOT / "partition_inputs/history"
OUT = ROOT / "orchestration"
DOMAINS = ("retail", "airline")
WIDTH = 8192
REPLY = "@reply"


def read(p):
    return json.loads(p.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def terms(text):
    s = re.sub(r"\S+@\S+", " emailaddress ", str(text).lower())
    s = re.sub(r"\d+", "num", s)
    return re.findall(r"[a-z]+", s)


def observation(content):
    """Expose shape, field names and low-cardinality status, not receipt identities."""
    text = str(content or "")
    if text.lower().lstrip().startswith(("error", "invalid")):
        return ["error"]
    try:
        x = json.loads(text)
    except (ValueError, TypeError):
        return ["text", str(min(6, len(text)//80))]
    row = x
    keys = []
    if isinstance(x, list):
        keys.extend(["list", str(min(len(x), 4))])
        row = x[0] if x else None
    if isinstance(row, dict):
        keys += [k for k in row if k.isalpha() or re.fullmatch("[a-z_]+", k)]
        keys += ["status_" + w for w in terms(row.get("status", ""))[:3]]
    return keys + [type(row).__name__]


@dataclass
class State:
    users: list = field(default_factory=list)
    replies: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    obs: list = field(default_factory=list)
    last: str = "start"

    def advance(self, m):
        role = m["role"]
        if role == "system":
            return
        if role == "user":
            self.users.append(terms(m.get("content"))[:160])
        elif role == "assistant":
            if m.get("tool_calls"):
                return  # Only the matching receipt reveals the executed tool.
            self.replies.append(terms(m.get("content"))[-120:])
        elif role == "tool":
            self.calls.append(m["name"])
            self.obs = observation(m.get("content"))
        else:
            raise ValueError(role)
        self.last = role

    def features(self, text_only=False):
        f = {}

        def bag(prefix, words, weight, pairs=False):
            for w in words:
                f[prefix + w] = weight
            if pairs:
                for a, b in zip(words, words[1:]):
                    f[prefix + a + ":" + b] = .55 * weight

        u = self.users[-1] if self.users else []
        bag("u_", u, 1., True)
        if text_only:
            return f
        last = self.calls[-1] if self.calls else "@start"
        context = self.last + "|" + last
        f["source_" + self.last] = 3.
        f["last_" + last] = 3.
        f["ctx_" + context] = 3.
        f["prev2_" + "|".join(self.calls[-2:])] = 1.6
        f["n_" + str(min(6, len(self.calls)))] = 1.3
        f["turn_" + str(min(6, len(self.users)))] = 1.
        f["repeat_" + str(min(4, self.calls.count(last)))] = 1.
        bag("done_", self.calls, 1.4)
        bag("obs_", self.obs, .85)
        bag(context + "/", u, .8)
        if self.users:
            bag("start_", self.users[0], .55)
            for words in self.users[-4:]:
                bag("intent_", words, .55)
        if self.replies:
            bag("reply_", self.replies[-1], .75, True)
        return f


def matrix(features):
    return normalize(FeatureHasher(n_features=WIDTH, input_type="dict").transform(features))


def prefix(messages):
    state = State()
    for m in messages:
        state.advance(m)
    return state


def decisions(messages):
    state, pending = State(), None
    for m in messages:
        if m["role"] == "assistant":
            if pending:
                raise ValueError("Unanswered call")
            calls = m.get("tool_calls") or []
            if len(calls) > 1:
                raise ValueError("Only single calls are supported")
            name = calls[0]["function"]["name"] if calls else REPLY
            pending = name if calls else None
            yield state.features(), state.features(True), name, state.calls[-1] if state.calls else None
        if m["role"] == "tool":
            if pending != m["name"]:
                raise ValueError("Call/receipt mismatch")
            pending = None
        state.advance(m)
    if pending:
        raise ValueError("Missing receipt")


def allocation(meta):
    tasks = defaultdict(set)
    owner = {}
    for task, user in meta:
        if owner.setdefault(task, user) != user:
            raise ValueError("Task spans two users")
        tasks[user].add(task)
    assign, load = {}, [0]*5
    for user in sorted(tasks, key=lambda u: (-len(tasks[u]), u)):
        fold = load.index(min(load))
        assign[user] = fold
        load[fold] += len(tasks[user])
    return {t: assign[u] for t, u in owner.items()}


class Dataset:
    def __init__(self, domain):
        self.domain = domain
        base = ROOT / "partition" / domain / "serial" / "2560" / "plans.json"
        self.fixed = read(base)["serial"]
        self.names = sorted(self.fixed["skill_to_slot"])
        self.ids = {s: i for i, s in enumerate(self.names)}
        raw = [(p.stem.removesuffix("-"+domain), r) for p in sorted(HISTORY.glob("*-"+domain+".json"))
               for r in read(p)]
        split = allocation([(r["task_id"], r["info"]["task"]["user_id"]) for _, r in raw])
        users = sorted({r["info"]["task"]["user_id"] for _, r in raw})
        self.split = [[t for t in sorted(split) if split[t] == i] for i in range(5)]
        from scipy.sparse import vstack
        metadata, vectors, texts, xx, uu = [], [], [], [], []
        for episode, (model, row) in enumerate(raw):
            user = users.index(row["info"]["task"]["user_id"])
            task = row["task_id"]
            for step, (fv, txt, label, prev) in enumerate(decisions(row["traj"])):
                y = self.ids[label] if label != REPLY else -1
                vectors.append(fv)
                texts.append(txt)
                metadata.append((split[task], user, task, episode, step, int(model != "gpt-4o"),
                                 self.ids[prev] if prev else -1, y))
            if len(vectors) > 2048 or episode == len(raw)-1:
                xx.append(matrix(vectors))
                uu.append(matrix(texts))
                vectors, texts = [], []
        self.x, self.text = vstack(xx, format="csr"), vstack(uu, format="csr")
        (self.fold, self.user, self.task, self.ep, self.step, self.model,
         self.prev, self.y) = np.array(metadata, dtype=np.int32).T
        if len(np.unique(self.ep)) != len(raw):
            raise ValueError("A trajectory has no decisions")

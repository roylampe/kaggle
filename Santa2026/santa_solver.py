#!/usr/bin/env python3
"""
Santa 2026 - arithmetic-program puzzle solver (beam search with backward lookahead).

Rules (inferred from puzzles.csv / public_submission.csv; all 1000 public solutions obey them):
  * registers start as `starting_values` followed by zeros (`registers` slots in total)
  * an instruction is [op, a, b, dest] with op in + - * /  ->  R[dest] = R[a] op R[b]
  * values must stay in [0, value_limit]; division must be exact (no divide by zero)
  * every target must appear in some register at SOME point during the run
  * score = number of instructions (lower is better)

Search idea
  Cost = (#targets not already present) + (#helper values).  A target that is exactly
  one operation away from the current value set is always added immediately ("closure").
  The real work is choosing helper values.  For a state S we compute backwards:
     G1 = values v such that adding v makes some target one op away
     G2 = values w such that adding w makes some member of G1 one op away
  and rank candidate helpers (anything one op from S) by whether they land in G1 / G2.

Usage
  python santa_solver.py --puzzle 14 --seconds 120
  python santa_solver.py --puzzle 14 --seconds 120 --compare public_submission.csv
  python santa_solver.py --all --seconds 20 --out my_submission.csv   (writes a full file;
        puzzles that are not solved fall back to the --compare solution if one is given)
"""
import argparse
import csv
import json
import math
import random
import sys
import time

# --------------------------------------------------------------------------- verification


def simulate(starting, targets, limit, nregs, program):
    """Return (ok, message, score). Implements the inferred rules."""
    if len(starting) > nregs:
        return False, "too many starting values", None
    R = [0] * nregs
    for i, v in enumerate(starting):
        R[i] = v
    need = set(targets)
    need -= set(starting)
    for n, (op, a, b, d) in enumerate(program):
        if not (0 <= a < nregs and 0 <= b < nregs and 0 <= d < nregs):
            return False, f"step {n}: register out of range", None
        x, y = R[a], R[b]
        if op == "+":
            r = x + y
        elif op == "-":
            r = x - y
        elif op == "*":
            r = x * y
        elif op == "/":
            if y == 0 or x % y:
                return False, f"step {n}: bad division {x}/{y}", None
            r = x // y
        else:
            return False, f"step {n}: bad op {op!r}", None
        if r < 0 or r > limit:
            return False, f"step {n}: value {r} out of range", None
        R[d] = r
        need.discard(r)
    if need:
        return False, f"{len(need)} targets never produced", None
    return True, "ok", len(program)


# --------------------------------------------------------------------------- search helpers


def one_op(S, Sset, limit):
    """All new values reachable with one op from S -> (op, a, b). Values are positive, <= limit."""
    out = {}
    for i, a in enumerate(S):
        for b in S[i:]:
            s = a + b
            if s <= limit and s not in Sset and s not in out:
                out[s] = ("+", a, b)
            p = a * b
            if p <= limit and p not in Sset and p not in out:
                out[p] = ("*", a, b)
            if a != b:
                if a > b:
                    d = a - b
                    if d not in Sset and d not in out:
                        out[d] = ("-", a, b)
                    if a % b == 0:
                        q = a // b
                        if q not in Sset and q not in out:
                            out[q] = ("/", a, b)
                else:
                    d = b - a
                    if d not in Sset and d not in out:
                        out[d] = ("-", b, a)
                    if b % a == 0:
                        q = b // a
                        if q not in Sset and q not in out:
                            out[q] = ("/", b, a)
    return out


def find_one_op(S, Sset, t, limit):
    """If t is exactly one op from S return (op, a, b) else None."""
    for a in S:
        b = t - a
        if b >= 0 and b in Sset:
            return ("+", a, b)
        b = a - t
        if b >= 0 and a >= t and b in Sset:
            return ("-", a, b)
        if a and t % a == 0 and (t // a) in Sset:
            return ("*", a, t // a)
        if a and a % t == 0 and (a // t) in Sset and t:
            return ("/", a, a // t)
    return None


def partners(S, t, limit):
    """Values v such that t is one op from S+{v} (excluding those already in S)."""
    res = set()
    for u in S:
        v = t - u
        if v > 0:
            res.add(v)
        v = u - t
        if v > 0:
            res.add(v)
        v = t + u
        if v <= limit:
            res.add(v)
        if u and t % u == 0:
            res.add(t // u)
        if t and u % t == 0:
            res.add(u // t)
        v = t * u
        if v <= limit:
            res.add(v)
    if t % 2 == 0:
        res.add(t // 2)
    r = math.isqrt(t)
    if r * r == t:
        res.add(r)
    return res


class State:
    __slots__ = ("S", "Sset", "steps", "remaining", "helpers", "key")

    def __init__(self, S, steps, remaining, helpers):
        self.S = S
        self.Sset = set(S)
        self.steps = steps
        self.remaining = remaining
        self.helpers = helpers
        self.key = frozenset(S)


def closure(st, limit):
    """Add every target that is one op away (repeat until none)."""
    changed = True
    while changed and st.remaining:
        changed = False
        for t in list(st.remaining):
            f = find_one_op(st.S, st.Sset, t, limit)
            if f:
                st.S.append(t)
                st.Sset.add(t)
                st.steps.append((f[0], f[1], f[2], t))
                st.remaining.discard(t)
                changed = True
        if changed:
            st.key = frozenset(st.S)
    return st


try:
    import numpy as np
except ImportError:  # pure-python fallback still works, just slower
    np = None
_NP_LIMIT = 1 << 61
USE_POTENTIAL = False   # experimental distance-to-completion ranking: slower, no gain on puzzle 14
SCALE_TAU = 1.0   # how sharply scale-proximity is rewarded (log2 units)
np_seed = np.random.seed(0) if np is not None else None


def _np_grids(S, limit):
    """Vectorised one-op candidates from S (int64 safe when limit < 2**61)."""
    a = np.array(S, dtype=np.int64)[:, None]
    b = a.T
    pos = b > 0
    bs = np.where(pos, b, 1)
    sums = (a + b)
    prods = np.where(pos & (a <= limit // bs), a * b, 0)
    diffs = a - b
    quots = np.where(pos & (a % bs == 0), a // bs, 0)
    allv = np.concatenate([sums[sums <= limit], prods[prods > 0], diffs[diffs > 0], quots[quots > 0]])
    return np.unique(allv)


def _np_partners(S, g, w, limit):
    """For goal values g (weights w) return (values, weights) of partner values wrt S."""
    u = np.array(S, dtype=np.int64)[None, :]
    t = np.asarray(g, dtype=np.int64)[:, None]
    W = np.asarray(w, dtype=np.float64)[:, None] * np.ones((1, u.shape[1]))
    us = np.where(u > 0, u, 1)
    ts = np.where(t > 0, t, 1)
    outs, ws = [], []
    for v, m in (
        (t - u, (t - u) > 0),
        (u - t, (u - t) > 0),
        (t + u, (t + u) <= limit),
        (t // us, (u > 0) & (t % us == 0)),
        (u // ts, (t > 0) & (u % ts == 0)),
        (np.where(u <= limit // ts, t * u, 0), (t > 0) & (u <= limit // ts)),
    ):
        outs.append(v[m])
        ws.append(W[m])
    return np.concatenate(outs), np.concatenate(ws)


def expand_children(st, limit, rng, max_children, mode="free"):
    """Rank helper candidates for `st`; return list of (priority, value, (op,a,b)).
    mode: 'free' = normal, 'second' = only G1/G2 helpers matter, 'last' = only G1 helpers matter."""
    S, Sset = st.S, st.Sset
    # level-1 goals (cheap)
    G1 = {}
    for t in st.remaining:
        for v in partners(S, t, limit):
            if v not in Sset:
                G1[v] = G1.get(v, 0) + 1
    if mode == "last":
        out = []
        for v, c in G1.items():
            how = find_one_op(S, Sset, v, limit)
            if how:
                out.append((3000 + 100 * c + rng.random(), v, how))
        out.sort(key=lambda x: -x[0])
        return out[:max_children]
    if np is not None and limit < _NP_LIMIT:
        cv = _np_grids(S, limit)
        cv = cv[~np.isin(cv, np.fromiter(Sset, dtype=np.int64, count=len(Sset)))]
        if cv.size == 0:
            return []
        pr = np.zeros(cv.size)
        if G1:
            g = np.fromiter(G1.keys(), dtype=np.int64, count=len(G1))
            gw = np.fromiter(G1.values(), dtype=np.float64, count=len(G1))
            idx = np.searchsorted(cv, g)
            idx[idx >= cv.size] = cv.size - 1
            hit = cv[idx] == g
            pr[idx[hit]] = 3000 + 100 * gw[hit]
            vals, wts = _np_partners(S, g, gw, limit)
            if vals.size:
                idx = np.searchsorted(cv, vals)
                idx[idx >= cv.size] = cv.size - 1
                hit = (cv[idx] == vals) & (pr[idx] == 0)
                p2 = np.zeros(cv.size)
                np.add.at(p2, idx[hit], wts[hit])
                m = (pr == 0) & (p2 > 0)
                pr[m] = 2000 + np.minimum(p2[m], 99)
        # weak candidates: prefer values whose magnitude is close to a remaining target (scale proximity)
        weak_mask = pr == 0
        if weak_mask.any() and st.remaining:
            tl = np.log2(np.fromiter(st.remaining, dtype=np.float64, count=len(st.remaining)))
            cl = np.log2(cv[weak_mask].astype(np.float64))
            dist = np.abs(cl[:, None] - tl[None, :]).min(axis=1)
            pr[weak_mask] = 900.0 * np.exp(-dist / SCALE_TAU)
        noise = np.random.random(cv.size) * 5.0
        key = pr + noise
        order = np.argsort(-key)
        strong_n = int((pr >= 1000).sum())
        keep_idx = list(order[: min(strong_n, max_children)])
        if mode != "second" and len(keep_idx) < max_children:
            weak = order[strong_n:]
            room = max_children - len(keep_idx)
            if weak.size:
                top = list(weak[: (room + 1) // 2])               # best by scale proximity
                rest = weak[(room + 1) // 2:]
                extra = room - len(top)
                if extra > 0 and rest.size:
                    top += list(rng.sample(list(rest), min(extra, rest.size)))
                keep_idx += top
        return [(float(key[i]), int(cv[i]), find_one_op(S, Sset, int(cv[i]), limit)) for i in keep_idx]
    # ---- pure python fallback
    cands = one_op(S, Sset, limit)
    G2 = {}
    for g in G1:
        for w in partners(S, g, limit):
            if w not in Sset and w not in G1:
                G2[w] = G2.get(w, 0) + G1[g]
    scored = []
    for v, how in cands.items():
        if v in G1:
            pr = 3000 + 100 * G1[v]
        elif v in G2:
            pr = 2000 + min(G2[v], 99)
        else:
            pr = 0
        scored.append((pr + rng.random(), v, how))
    scored.sort(key=lambda x: -x[0])
    strong = [x for x in scored if x[0] >= 1000]
    weak = [x for x in scored if x[0] < 1000]
    keep = strong[:max_children]
    room = max_children - len(keep)
    if mode != "second" and room > 0 and weak:
        keep += rng.sample(weak, min(room, len(weak)))
    return keep


def potential(st, limit):
    """Estimated extra helpers needed: sum over remaining targets of d(t) in {1,2,3}.
       d=1: one helper (one op from S) makes t one op away;  d=2: one helper makes a d=1-helper
       reachable;  d=3: anything else.  Lower is better.  (Needs numpy; returns None otherwise.)"""
    if np is None or limit >= _NP_LIMIT:
        return None
    S = st.S
    cv = _np_grids(S, limit)
    cv = cv[~np.isin(cv, np.fromiter(st.Sset, dtype=np.int64, count=len(st.Sset)))]
    if cv.size == 0:
        return 3 * len(st.remaining)

    def hits(vals):
        if vals.size == 0:
            return False
        idx = np.searchsorted(cv, vals)
        idx[idx >= cv.size] = cv.size - 1
        return bool((cv[idx] == vals).any())

    h = 0
    for t in st.remaining:
        v1, _ = _np_partners(S, [t], [1.0], limit)
        if hits(v1):
            h += 1
            continue
        v1 = np.unique(v1)
        v2, _ = _np_partners(S, v1, np.ones(v1.size), limit) if v1.size else (v1, None)
        h += 2 if hits(v2) else 3
    return h


def state_score(st, nt):
    """Higher is better.  Done targets dominate; ties broken by proximity potential."""
    return (nt - len(st.remaining)) * 10000


def beam_from(root, limit, deadline, beam, fanout, rng, max_helpers):
    """Beam search from a (closed) root state; add at most `max_helpers` helper values.
    Returns a complete State or None."""
    nt = len(root.remaining) + len(root.steps)  # only used for relative scoring
    if not root.remaining:
        return root
    level = [root]
    for depth in range(1, max_helpers + 1):
        if time.time() > deadline:
            return None
        children = {}
        for st in level:
            mode = "last" if depth == max_helpers else ("second" if depth == max_helpers - 1 else "free")
            for pr, v, how in expand_children(st, limit, rng, fanout, mode):
                key = st.key | {v}
                if key in children and children[key][0] >= pr:
                    continue
                children[key] = (pr, st, v, how)
        if not children:
            return None
        ranked = sorted(children.values(), key=lambda x: -x[0])[: beam * 3]
        nxt = {}
        for pr, st, v, how in ranked:
            ns = State(st.S + [v], st.steps + [(how[0], how[1], how[2], v)], set(st.remaining), st.helpers + 1)
            closure(ns, limit)
            if not ns.remaining:
                return ns
            pot = potential(ns, limit) if USE_POTENTIAL else None
            if pot is None:
                sc = state_score(ns, nt) + pr * 0.01 + rng.random()
            else:   # done targets dominate, then estimated helpers still needed
                sc = state_score(ns, nt) - 300.0 * pot + pr * 0.01 + rng.random()
            if ns.key not in nxt or nxt[ns.key][0] < sc:
                nxt[ns.key] = (sc, ns)
        level = [x for _, x in sorted(nxt.values(), key=lambda x: -x[0])[:beam]]
        if not level:
            return None
    return None


def beam_search(starting, targets, limit, deadline, beam=300, fanout=12, seed=0, max_helpers=60):
    rng = random.Random(seed)
    tset = set(targets) - set(starting)
    root = State(list(starting), [], set(tset), 0)
    closure(root, limit)
    return beam_from(root, limit, deadline, beam, fanout, rng, max_helpers)


# --------------------------------------------------------------------------- large neighbourhood search


def rebuild_state(starting, targets, limit, steps, removed, soft=True):
    """Re-create a state from `steps`, dropping helper values in `removed`.
    Values that can no longer be built (they depended on removed ones) are dropped too."""
    tset = set(targets) - set(starting)
    pending = [r for (_, _, _, r) in steps if r not in removed and r not in tset]
    st = State(list(starting), [], set(tset), 0)
    progress = True
    while progress:
        progress = False
        for v in list(pending) + list(st.remaining):
            if v in st.Sset:
                continue
            f = find_one_op(st.S, st.Sset, v, limit)
            if f:
                st.S.append(v)
                st.Sset.add(v)
                st.steps.append((f[0], f[1], f[2], v))
                st.remaining.discard(v)
                if v in pending:
                    pending.remove(v)
                progress = True
    # kept helpers that could not be rebuilt (they depended on removed values) stay as
    # pseudo-targets: they guide the search, and are pruned later if they turn out unnecessary
    if soft:
        st.remaining |= set(pending)
    st.key = frozenset(st.S)
    return st


def lns(starting, targets, limit, steps, deadline, rng, beam=60, fanout=10, verbose=None, plateau=True,
        uphill=0.15, patience=40, kmax=12):
    """Improve `steps` (value-space program) by repeatedly removing a few helper values and
    re-solving that part with a small beam search.  Equal-length moves are accepted (plateau
    moves), occasional +1 moves escape local minima, and after `patience` iterations with no
    new best we jump back to the best solution."""
    tset = set(targets) - set(starting)
    steps = prune_steps(tset, steps)
    best = list(steps)
    cur = list(steps)
    it = last_gain = 0
    while time.time() < deadline:
        it += 1
        helpers = [r for (_, _, _, r) in cur if r not in tset]
        if not helpers:
            break
        k = rng.randint(2, min(kmax, len(helpers)))
        if rng.random() < 0.5:                       # contiguous window (in construction order)
            i = rng.randint(0, len(helpers) - k)
            removed = set(helpers[i:i + k])
        else:                                        # random subset
            removed = set(rng.sample(helpers, k))
        root = rebuild_state(starting, targets, limit, cur, removed, soft=rng.random() < 0.7)
        base = len(root.steps) + len(root.remaining)
        relax = 1 if (rng.random() < uphill and len(cur) <= len(best) + 1) else 0
        allowed = len(cur) - base + relax
        if allowed < 0:
            continue
        found = beam_from(root, limit, deadline, beam, fanout, rng, allowed)
        if found is not None:
            new = prune_steps(tset, found.steps)
            if len(new) < len(cur) or (len(new) <= len(cur) + relax and (plateau or relax)):
                cur = new
            if len(cur) < len(best):
                best = list(cur)
                last_gain = it
                if verbose:
                    verbose(len(best), it)
        if it - last_gain > patience:
            cur, last_gain = list(best), it
    return best


def polish(starting, targets, limit, steps, deadline, rng, beam=40, fanout=10):
    """Systematic (non-random) improvement moves on a finished program:
       1. rewire-and-delete: remove one helper; if everything that used it can be re-derived
          from the other values with different operand pairs, the program shrinks by one.
       2. exhaustive 2-for-1: remove every pair of helpers and try to rebuild with ONE new value.
       Restarts whenever something improves; stops at the deadline or when nothing helps."""
    import itertools
    tset = set(targets) - set(starting)
    cur = prune_steps(tset, steps)
    improved = True
    while improved and time.time() < deadline:
        improved = False
        helpers = [r for (_, _, _, r) in cur if r not in tset]
        for h in helpers:                                    # move 1
            if time.time() > deadline:
                break
            root = rebuild_state(starting, targets, limit, cur, {h}, soft=False)
            if not root.remaining:
                new = prune_steps(tset, root.steps)
                if len(new) < len(cur):
                    cur, improved = new, True
                    break
        if improved:
            continue
        for h1, h2 in itertools.combinations(helpers, 2):    # move 2
            if time.time() > deadline:
                break
            for soft in (True, False):
                root = rebuild_state(starting, targets, limit, cur, {h1, h2}, soft=soft)
                allowed = len(cur) - (len(root.steps) + len(root.remaining)) - 1
                if allowed < 0:
                    continue
                f = beam_from(root, limit, min(deadline, time.time() + 5), beam, fanout, rng, allowed)
                if f is not None:
                    new = prune_steps(tset, f.steps)
                    if len(new) < len(cur):
                        cur, improved = new, True
                        break
            if improved:
                break
    return cur


# --------------------------------------------------------------------------- program <-> value-space steps


def program_to_steps(starting, nregs, program):
    """Convert a register program back into value-space steps (op, x, y, result)."""
    R = [0] * nregs
    for i, v in enumerate(starting):
        R[i] = v
    steps, seen = [], set(starting)
    for op, a, b, d in program:
        x, y = R[a], R[b]
        r = {"+": x + y, "-": x - y, "*": x * y}.get(op) if op != "/" else x // y
        R[d] = r
        if r not in seen:
            seen.add(r)
            steps.append((op, x, y, r))
    return steps


# --------------------------------------------------------------------------- program assembly


def prune_steps(targets, steps):
    """Drop steps whose result is neither a target nor (transitively) used by one."""
    tset = set(targets)
    producer = {r: i for i, (_, _, _, r) in enumerate(steps)}
    needed, stack = set(), [t for t in tset if t in producer]
    while stack:
        v = stack.pop()
        if v in needed:
            continue
        needed.add(v)
        _, x, y, _ = steps[producer[v]]
        for z in (x, y):
            if z in producer and z not in needed:
                stack.append(z)
    return [s for s in steps if s[3] in needed]


def allocate(starting, steps, nregs):
    """Map value-space steps to register instructions (registers are recycled after last use)."""
    last = {}
    for i, (_, x, y, _) in enumerate(steps):
        last[x] = i
        last[y] = i
    reg_of = {v: i for i, v in enumerate(starting)}
    free = [r for r in range(nregs) if r >= len(starting)]
    free += [reg_of[v] for v in starting if v not in last]
    prog = []
    for i, (op, x, y, r) in enumerate(steps):
        rx, ry = reg_of[x], reg_of[y]
        for z in {x, y}:
            if last[z] == i:
                free.append(reg_of[z])
        if not free:
            return None
        d = free.pop(0)
        reg_of[r] = d
        prog.append([op, rx, ry, d])
        if r not in last:
            free.append(d)
    return prog


def prune_and_allocate(starting, targets, steps, nregs):
    return allocate(starting, prune_steps(targets, steps), nregs)


def _worker(args):
    """One process: if no start is given, do multi-start (quick beam + short LNS) and keep the best."""
    starting, targets, limit, steps, seconds, seed, beam, fanout, do_polish = args
    rng = random.Random(seed)
    if np is not None:
        np.random.seed(seed % (2**32))
    t0 = time.time()
    deadline = t0 + seconds
    tset = set(targets) - set(starting)
    if steps is not None:
        if do_polish:   # spend the first 40% of the budget on the systematic moves
            steps = polish(starting, targets, limit, steps, t0 + 0.4 * seconds, rng)
        return lns(starting, targets, limit, steps, deadline, rng, beam=beam, fanout=fanout)
    best = None
    slice_s = max(8.0, seconds / 4)
    while time.time() < deadline:
        sd = min(deadline, time.time() + slice_s)
        st = None
        b = rng.choice((60, 100, 200))
        while st is None and time.time() < sd:
            st = beam_search(starting, targets, limit, sd, beam=b, fanout=fanout, seed=rng.randrange(10**6))
            b = int(b * 1.5)
        if st is None:
            continue
        cand = lns(starting, targets, limit, prune_steps(tset, st.steps), sd, rng, beam=beam, fanout=fanout)
        if best is None or len(cand) < len(best):
            best = cand
    return best


def solve_puzzle(row, seconds, beam, fanout, workers=1, warm=None, verbose=True, round_seconds=30, do_polish=False):
    """Quick beam search for a first solution, then rounds of parallel LNS.
    `warm` = an existing register program to start improving from (optional)."""
    import multiprocessing as mp
    starting = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    limit = int(row["value_limit"])
    nregs = int(row["registers"])
    t0 = time.time()
    best_steps = program_to_steps(starting, nregs, warm) if warm else None
    best_steps = prune_steps(set(targets) - set(starting), best_steps) if best_steps else None
    seed = random.randrange(10**6)
    pool = mp.Pool(workers) if workers > 1 else None
    try:
        while time.time() - t0 < seconds:
            span = min(round_seconds, seconds - (time.time() - t0))
            jobs = [(starting, targets, limit, best_steps, span, seed + i, beam, fanout, do_polish) for i in range(workers)]
            seed += workers
            res = pool.map(_worker, jobs) if pool else [_worker(jobs[0])]
            for r in res:
                if r is None:
                    continue
                prog = allocate(starting, r, nregs)
                if prog is None:
                    continue
                ok, msg, score = simulate(starting, targets, limit, nregs, prog)
                if ok and (best_steps is None or len(r) < len(best_steps)):
                    best_steps = r
                    if verbose:
                        print(f"  [{time.time()-t0:6.1f}s] {score} instructions", flush=True)
    finally:
        if pool:
            pool.terminate()
    if best_steps is None:
        return None
    prog = allocate(starting, best_steps, nregs)
    ok, msg, score = simulate(starting, targets, limit, nregs, prog)
    assert ok, msg
    return prog


# --------------------------------------------------------------------------- CLI / batch mode


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_submission(path, order, best):
    """Atomically write a submission file (only puzzles that have a program)."""
    import os
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in order:
            if pid in best:
                w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])
    os.replace(tmp, path)


def _valid(row, prog):
    if not prog:
        return False
    ok, _, _ = simulate(json.loads(row["starting_values"]), json.loads(row["targets"]),
                        int(row["value_limit"]), int(row["registers"]), prog)
    return ok


def _puzzle_job(args):
    """Run the requested modes on one puzzle and return the best valid program found."""
    row, known_prog, seconds, beam, fanout, modes, do_polish = args
    out = {"known": known_prog if _valid(row, known_prog) else None}
    for mode in modes:
        if mode == "warm" and out["known"] is None:
            continue
        try:
            prog = solve_puzzle(row, seconds, beam, fanout, workers=1, verbose=False, round_seconds=seconds,
                                warm=out["known"] if mode == "warm" else None, do_polish=do_polish)
        except Exception as e:  # never let one puzzle kill the whole batch
            print(f"  {row['id']} {mode}: error {e!r}", flush=True)
            prog = None
        out[mode] = prog if _valid(row, prog) else None
    cands = [(len(p), 0 if k == "known" else 1, k, p) for k, p in out.items() if p]
    best = min(cands, key=lambda c: (c[0], c[1])) if cands else None
    lens = {k: (len(p) if p else None) for k, p in out.items()}
    return row["id"], (best[3] if best else None), lens


def run_batch(a, rows, known):
    import multiprocessing as mp
    import os
    modes = [m for m in a.modes.split(",") if m]
    order = [r["id"] for r in rows]
    by_id = {r["id"]: r for r in rows}
    best = {}
    for pid, p in known.items():                       # baseline = best known solutions
        if pid in by_id and _valid(by_id[pid], p):
            best[pid] = p
    done_path = a.out + ".done"
    done = set()
    if a.resume and os.path.exists(a.out):             # resume: keep better programs already in --out
        for r in load_csv(a.out):
            if r["id"] in by_id:
                p = json.loads(r["program"])
                if _valid(by_id[r["id"]], p) and (r["id"] not in best or len(p) < len(best[r["id"]])):
                    best[r["id"]] = p
        if os.path.exists(done_path):
            done = set(open(done_path).read().split())
    todo = [r for r in rows if r["id"] not in done]
    base_total = sum(len(p) for p in best.values())
    write_submission(a.out, order, best)
    print(f"{len(todo)} puzzles to process ({len(done)} already done), modes={modes}, "
          f"{a.seconds}s per mode, {a.jobs} parallel jobs", flush=True)
    jobs = [(r, best.get(r["id"]), a.seconds, a.beam, a.fanout, modes, a.polish) for r in todo]
    t0 = time.time()
    n = improved = saved = 0
    pool = mp.Pool(a.jobs)
    try:
        for pid, prog, lens in pool.imap_unordered(_puzzle_job, jobs):
            n += 1
            old = len(best[pid]) if pid in best else None
            if prog is not None and (old is None or len(prog) < old):
                best[pid] = prog
                improved += 1
                saved += (old - len(prog)) if old is not None else 0
                write_submission(a.out, order, best)
            with open(done_path, "a") as f:
                f.write(pid + "\n")
            eta = (time.time() - t0) / n * (len(jobs) - n)
            flag = "  <-- IMPROVED" if (old is not None and prog is not None and len(prog) < old) else ""
            print(f"[{n}/{len(jobs)}] {pid}: " + " ".join(f"{k}={v}" for k, v in lens.items())
                  + f" -> best={len(best[pid]) if pid in best else None}{flag}   (ETA {eta/60:.0f} min)", flush=True)
    except KeyboardInterrupt:
        print("interrupted - the output file already holds the best programs found so far")
    finally:
        pool.terminate()
    write_submission(a.out, order, best)
    final_total = sum(len(p) for p in best.values())
    print(f"\nwrote {a.out}: {len(best)}/{len(rows)} puzzles, total instructions {base_total} -> {final_total} "
          f"({improved} puzzles improved, {saved} instructions saved)")


def main():
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", default="puzzles.csv")
    ap.add_argument("--puzzle", type=int, help="single puzzle number, e.g. 14 -> scored_0014")
    ap.add_argument("--all", action="store_true", help="batch mode: every puzzle, cold AND warm, keep the best")
    ap.add_argument("--modes", default="cold,warm", help="batch modes to run per puzzle (cold, warm or both)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="batch: puzzles solved in parallel")
    ap.add_argument("--first", type=int, help="batch: only the first N puzzles (for testing)")
    ap.add_argument("--resume", action="store_true", help="batch: continue a previous run using --out and --out.done")
    ap.add_argument("--seconds", type=float, default=60, help="time budget per puzzle (per mode in batch mode)")
    ap.add_argument("--beam", type=int, default=60, help="beam width inside LNS")
    ap.add_argument("--fanout", type=int, default=10, help="children expanded per beam state")
    ap.add_argument("--workers", type=int, default=1, help="single-puzzle mode: parallel LNS processes")
    ap.add_argument("--warm", action="store_true", help="single-puzzle mode: start from the --compare solution")
    ap.add_argument("--round", type=float, default=30, help="single-puzzle mode: seconds between syncing workers")
    ap.add_argument("--polish", action="store_true", help="warm runs: first try systematic rewire-delete and 2-for-1 moves")
    ap.add_argument("--compare", help="existing submission csv (id,program): baseline and warm-start source")
    ap.add_argument("--out", default="my_submission.csv")
    a = ap.parse_args()

    rows = load_csv(a.puzzles)
    known = {r["id"]: json.loads(r["program"]) for r in load_csv(a.compare)} if a.compare else {}

    if a.all:
        if a.first:
            rows = rows[: a.first]
        run_batch(a, rows, known)
        return

    pick = [r for r in rows if r["id"] == f"scored_{a.puzzle:04d}"] if a.puzzle else []
    if not pick:
        sys.exit("give --puzzle N or --all")
    for r in pick:
        print(f"{r['id']}: {len(json.loads(r['targets']))} targets, start={r['starting_values'][:40]}", flush=True)
        prog = solve_puzzle(r, a.seconds, a.beam, a.fanout, a.workers,
                            warm=known.get(r["id"]) if a.warm else None, round_seconds=a.round, do_polish=a.polish)
        kp = known.get(r["id"])
        if kp is not None:
            print(f"  known best = {len(kp)}")
        print(f"  solver result = {len(prog) if prog else None}")
        if prog:
            print("  program:", json.dumps(prog, separators=(",", ":")))
        if kp is not None and (prog is None or len(kp) < len(prog)):
            print("  (known solution is shorter/only one available)")


if __name__ == "__main__":
    main()
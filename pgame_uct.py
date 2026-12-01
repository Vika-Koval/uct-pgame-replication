"""
Replication of the P-game experiment from
Kocsis & Szepesvari, "Bandit Based Monte-Carlo Planning" (ECML 2006).

Algorithms: AB (alpha-beta), MC (uniform Monte-Carlo), MMMC (Monte-Carlo with
minimax value update) and UCT.

Usage:
    python3 pgame_uct.py fig2 [trees] [runs] [max_iters] [seed0] [bias]
    python3 pgame_uct.py fig3 [trees] [runs] [B] [bias]
    python3 pgame_uct.py test
"""
import sys, math, random, json
import numpy as np

CHECKPOINTS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]


# ----------------------------------------------------------------- P-game
class PGame:
    """Random P-game tree. Move values: MAX ~ U{0..127}, MIN ~ U{-127..0}.
    The leaf value is the sum of move values along the path; only the sign
    (win / draw / loss for MAX) matters. Nodes are indexed level by level:
    child c of node idx is idx*B + c, so no tree is stored explicitly."""

    def __init__(self, B, D, seed):
        self.B, self.D = B, D
        rng = np.random.default_rng(seed)
        s = np.zeros(1, dtype=np.int16)
        for l in range(D):                       # level l -> l+1 edges
            if l % 2 == 0:                       # MAX moves
                e = rng.integers(0, 128, size=len(s) * B, dtype=np.int16)
            else:                                # MIN moves
                e = rng.integers(-127, 1, size=len(s) * B, dtype=np.int16)
            s = np.repeat(s, B) + e
        self.sign = np.sign(s).astype(np.int8)   # +1 MAX wins, 0 draw, -1 MIN wins
        # exact minimax values of the root children (level 1)
        v = self.sign
        for l in range(D - 1, 0, -1):            # compute values of level l nodes
            v = v.reshape(-1, B)
            v = v.max(axis=1) if l % 2 == 0 else v.min(axis=1)
        self.root_vals = v.astype(int)           # length B
        self.correct = self.root_vals == self.root_vals.max()

    def failed(self, move):
        return not self.correct[move]


def offsets(B, D):
    return [(B ** l - 1) // (B - 1) for l in range(D + 2)]


# ------------------------------------------------------------ alpha-beta
def alphabeta(game):
    """Full alpha-beta (fixed move order). Returns (#leaves evaluated, move)."""
    B, D, sign = game.B, game.D, game.sign
    cnt = 0

    def ab(l, idx, alpha, beta):
        nonlocal cnt
        if l == D:
            cnt += 1
            return int(sign[idx])
        if l % 2 == 0:
            v = -2
            for c in range(B):
                v = max(v, ab(l + 1, idx * B + c, alpha, beta))
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
            return v
        v = 2
        for c in range(B):
            v = min(v, ab(l + 1, idx * B + c, alpha, beta))
            beta = min(beta, v)
            if alpha >= beta:
                break
        return v

    alpha, best, move = -2, -2, 0
    for c in range(B):
        v = ab(1, c, alpha, 2)
        if v > best:
            best, move = v, c
            alpha = max(alpha, v)
    return cnt, move


# ------------------------------------------------------------ rollouts
def rollout(game, l, idx):
    B, D = game.B, game.D
    while l < D:
        idx = idx * B + random.randrange(B)
        l += 1
    return (int(game.sign[idx]) + 1) / 2.0       # reward from MAX's view


# ------------------------------------------------------------------- MC
def run_mc(game, checkpoints):
    B = game.B
    n, w = [0] * B, [0.0] * B
    out, it = [], 0
    for cp in checkpoints:
        while it < cp:
            a = random.randrange(B)
            w[a] += rollout(game, 1, a)
            n[a] += 1
            it += 1
        out.append(max(range(B), key=lambda a: (w[a] / n[a] if n[a] else -1, random.random())))
    return out


# ----------------------------------------------------------------- MMMC
def run_mmmc(game, checkpoints):
    """Uniform action selection, tree grows by one node per iteration,
    values are backed up with minimax over the visited children."""
    B, D = game.B, game.D
    off = offsets(B, D)
    N, W, V = {}, {}, {}
    out, it = [], 0
    for cp in checkpoints:
        while it < cp:
            path, l, idx = [(0, 0)], 0, 0
            while l < D:
                idx = idx * B + random.randrange(B)
                l += 1
                path.append((l, idx))
                if N.get(off[l] + idx, 0) == 0:
                    break
            r = rollout(game, l, idx)
            for (pl, pi) in reversed(path):
                k = off[pl] + pi
                N[k] = N.get(k, 0) + 1
                W[k] = W.get(k, 0.0) + r
                vals = [V[off[pl + 1] + pi * B + c] for c in range(B)
                        if pl < D and (off[pl + 1] + pi * B + c) in V]
                if vals:
                    V[k] = max(vals) if pl % 2 == 0 else min(vals)
                else:
                    V[k] = W[k] / N[k]
            it += 1
        vals = [V.get(off[1] + c, -1) for c in range(B)]
        out.append(max(range(B), key=lambda a: (vals[a], random.random())))
    return out


# ------------------------------------------------------------------ UCT
def run_uct(game, checkpoints, bias="ucb1", c=math.sqrt(2)):
    """UCT. bias='ucb1'  : c * sqrt(ln t / s)
            bias='paper' : (ln t / s) ** (D/(2D-d))  (heuristic from the paper)"""
    if bias not in {"ucb1", "paper"}:
        raise ValueError(f"Unknown UCT exploration rule: {bias}")
    B, D = game.B, game.D
    off = offsets(B, D)
    N, W = {}, {}
    log = math.log
    out, it = [], 0
    for cp in checkpoints:
        while it < cp:
            path, l, idx = [0], 0, 0
            while l < D:
                base = off[l + 1] + idx * B
                unvisited = [ch for ch in range(B) if N.get(base + ch, 0) == 0]
                if unvisited:
                    ch = random.choice(unvisited)
                    idx, l = idx * B + ch, l + 1
                    path.append(off[l] + idx)
                    break
                lnt = log(N[off[l] + idx])
                best, bch = -1e9, 0
                maxp = (l % 2 == 0)
                remaining = D - l
                expo = D / (2 * remaining + l)
                for ch in range(B):
                    n = N[base + ch]
                    q = W[base + ch] / n
                    if not maxp:
                        q = 1.0 - q
                    bonus = c * math.sqrt(lnt / n) if bias == "ucb1" else (lnt / n) ** expo
                    s = q + bonus
                    if s > best:
                        best, bch = s, ch
                idx, l = idx * B + bch, l + 1
                path.append(off[l] + idx)
            r = rollout(game, l, idx)
            for k in path:
                N[k] = N.get(k, 0) + 1
                W[k] = W.get(k, 0.0) + r
            it += 1
        base = off[1]
        out.append(max(range(B), key=lambda a: ((W[base + a] / N[base + a]) if (base + a) in N else -1,
                                                random.random())))
    return out


# ------------------------------------------------------------- experiments
def fine_checkpoints(max_iters, ratio=1.5, start=10):
    out, x = [], float(start)
    while x <= max_iters:
        out.append(int(round(x))); x *= ratio
    return sorted(set(out + [max_iters]))


def failure_curves(B, D, trees, runs, max_iters, seed0=0, algos=("MC", "MMMC", "UCT"), bias="ucb1", fine=False):
    cps = fine_checkpoints(max_iters) if fine else [x for x in CHECKPOINTS if x <= max_iters]
    fails = {a: np.zeros(len(cps)) for a in algos}
    ab_curve = np.zeros(len(cps))
    ab_leaves = []
    total = 0
    for t in range(trees):
        g = PGame(B, D, seed0 + t)
        L, mv = alphabeta(g)
        ab_leaves.append(L)
        nc = g.correct.sum()
        for i, cp in enumerate(cps):             # AB: random move if budget not enough
            ab_curve[i] += 0.0 if cp >= L else 1 - nc / B
        for r in range(runs):
            random.seed(seed0 * 1000003 + t * 1009 + r)
            for a in algos:
                f = {"MC": lambda: run_mc(g, cps), "MMMC": lambda: run_mmmc(g, cps),
                     "UCT": lambda: run_uct(g, cps, bias)}[a]
                mv = f()
                fails[a] += np.array([g.failed(m) for m in mv], dtype=float)
            total += 1
    res = {a: (fails[a] / total).tolist() for a in algos}
    res["AB"] = (ab_curve / trees).tolist()
    return {"B": B, "D": D, "checkpoints": cps, "fail": res,
            "ab_leaves_mean": float(np.mean(ab_leaves)), "trees": trees, "runs": runs,
            "seed0": seed0, "bias": bias}


def iters_needed(B, D, trees, runs, max_iters, thr=0.05, seed0=0, bias="ucb1"):
    """First checkpoint at or below thr with no later sampled violation."""
    res = failure_curves(B, D, trees, runs, max_iters, seed0, algos=("UCT",), bias=bias, fine=True)
    f = res["fail"]["UCT"]
    for i, cp in enumerate(res["checkpoints"]):
        if all(x <= thr for x in f[i:]):          # stays below the threshold from here on
            return cp, res
    return None, res


def check_implementation():
    # A tempting MAX move has a losing reply. The other move forces a draw.
    trap = PGame(2, 2, 0)
    trap.sign = np.array([1, -1, 0, 0], dtype=np.int8)
    assert alphabeta(trap)[1] == 1
    assert rollout(trap, 2, 0) == 1.0
    assert rollout(trap, 2, 1) == 0.0
    assert rollout(trap, 2, 2) == 0.5
    for bias in ("ucb1", "paper"):
        random.seed(42)
        assert run_uct(trap, [1000], bias) == [1]

    # Check the vectorized oracle and alpha-beta against recursive minimax.
    for B, D in [(2, 1), (2, 6), (3, 5)]:
        for seed in range(20):
            game = PGame(B, D, seed)

            def minimax(depth, index):
                if depth == D:
                    return int(game.sign[index])
                values = (minimax(depth + 1, index * B + c) for c in range(B))
                return (max if depth % 2 == 0 else min)(values)

            assert game.root_vals.tolist() == [minimax(1, c) for c in range(B)]
            leaves, move = alphabeta(game)
            assert 0 < leaves <= B ** D
            assert not game.failed(move)

    for bias in ("ucb1", "paper"):
        args = (2, 6, 3, 2, 100)
        result = failure_curves(*args, bias=bias)
        assert result == failure_curves(*args, bias=bias)
        assert all(0 <= x <= 1 for curve in result["fail"].values() for x in curve)
    print("Passed: 60 minimax/alpha-beta comparisons, a MIN trap with both UCT rules, "
          "terminal rewards, and deterministic experiment smoke tests.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        check_implementation()
    elif mode == "fig2":
        trees, runs, mx = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0   # run several chunks with different seeds
        bias = sys.argv[6] if len(sys.argv) > 6 else "ucb1"
        out = [failure_curves(B, D, trees, runs, mx, seed0, bias=bias)
               for B, D in [(2, 20), (8, 8)]]
        suffix = "_paper" if bias == "paper" else ""
        with open(f"fig2{suffix}_results_{seed0}.json", "w") as output:
            json.dump(out, output)
    elif mode == "fig3":
        trees, runs = int(sys.argv[2]), int(sys.argv[3])
        cfgs = {2: [6, 8, 10, 12, 14, 16], 4: [4, 6, 8], 8: [2, 4, 6]}
        out = []
        only = int(sys.argv[4]) if len(sys.argv) > 4 else None   # run only one B per call
        bias = sys.argv[5] if len(sys.argv) > 5 else "ucb1"
        for B, Ds in cfgs.items():
            if only is not None and B != only:
                continue
            for D in Ds:
                mx = int(min(100000, max(300, 40 * B ** (D / 2))))
                cp, res = iters_needed(B, D, trees, runs, mx, seed0=5000, bias=bias)
                out.append({**res, "iters": cp, "max_iters": mx, "threshold": 0.05})
                print(B, D, cp, flush=True)
        suffix = "_paper" if bias == "paper" else ""
        with open(f"fig3{suffix}_results_B{only}.json", "w") as output:
            json.dump(out, output)

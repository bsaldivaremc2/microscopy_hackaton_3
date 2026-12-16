"""Rollout (one-step lookahead + Monte-Carlo continuation) policy for AtomFab, using only the public observation:
target, neighbours, protected sites, budgets, action mask and the published per-site rates
(intended exchange, unintended exchange, damage, miss) for each dose. The internal model:
  intended -> Si moves to the commanded carbon; unintended -> Si moves to another legal neighbour (uniform);
  damage -> terminal failure (penalised); miss -> nothing. Every command costs its dose.
Value of an episode = W_SUCCESS*success - W_DAMAGE*damage - W_EXPOSURE*exposure - W_ACTION*actions
(the starter's shaped-reward weights for completion, damage, exposure and actions).
Base policy inside rollouts: expected matching-distance progress per cost (the "dose-aware" idea).
Root: every legal command is scored by the mean value of M rollouts; ties broken by the base score."""
import numpy as np
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from atomfab_gym import decode_action, encode_action

W_SUCCESS, W_DAMAGE, W_EXPOSURE, W_ACTION = 6.0, 4.0, 0.08, 0.02
TERMINAL_DAMAGE = False   # tuning (seed 845319, 32 eps): False 0.875/0.812 vs True 0.844/0.656 (trimer/hexagon completion)


@lru_cache(maxsize=8)
def _hops(nb_bytes, prot_bytes, n):
    nb = np.frombuffer(nb_bytes, np.int32).reshape(n, 3); prot = np.frombuffer(prot_bytes, np.int8).astype(bool)
    o, d = np.where(nb >= 0); dst = nb[o, d]; ok = ~(prot[o] | prot[dst])
    g = csr_matrix((np.ones(ok.sum()), (o[ok], dst[ok])), shape=(n, n)); return shortest_path(g, directed=False, unweighted=True)


class Model:
    def __init__(s, obs):
        s.nb = obs["neighbors"].astype(np.int32); s.prot = obs["protected"].astype(bool); n = len(s.nb)
        s.H = _hops(s.nb.tobytes(), obs["protected"].astype(np.int8).tobytes(), n)
        s.targets = np.flatnonzero(obs["target_si"][0]); s.rates = obs["site_rates"]; s.Ht = s.H[:, s.targets]

    def dist(s, sites):
        c = s.Ht[sites]; c = np.where(np.isfinite(c), c, 1e3); r, k = linear_sum_assignment(c); return c[r, k].sum()

    def legal_dirs(s, sites, i):
        occ = set(sites.tolist()); dests = s.nb[sites[i]]
        return [d for d in range(3) if dests[d] >= 0 and not s.prot[dests[d]] and dests[d] not in occ]

    def base(s, sites, act_left, exp_left):
        """Best (slot, dir, dose) by expected progress per cost, or None."""
        d0 = s.dist(sites); best = None
        for i in range(len(sites)):
            dirs = s.legal_dirs(sites, i)
            gains = {}
            for d in dirs:
                m = sites.copy(); m[i] = s.nb[sites[i], d]; gains[d] = d0 - s.dist(m)
            for d in dirs:
                other = [gains[e] for e in dirs if e != d]; dest = s.nb[sites[i], d]
                for dose in range(1, min(3, exp_left) + 1):
                    p_in, p_un, p_dm, _ = s.rates[dest, dose - 1]
                    ev = p_in * gains[d] + p_un * (np.mean(other) if other else 0.0)
                    cost = dose + 0.7 + 22 * p_dm + 2 * p_un
                    sc = (ev / cost, gains[d])
                    if best is None or sc > best[0]: best = (sc, (i, d, dose))
        return None if best is None or best[0][1] <= 0 and best[0][0] <= 0 else best[1]

    def apply(s, sites, cmd, rng):
        i, d, dose = cmd; dest = s.nb[sites[i], d]; p = s.rates[dest, dose - 1]; u = rng.random(); dmg = 0
        sites = sites.copy()
        if u < p[0]: sites[i] = dest
        elif u < p[0] + p[1]:
            others = [e for e in s.legal_dirs(sites, i) if e != d]
            if others: sites[i] = s.nb[sites[i], rng.choice(others)]
        elif u < p[0] + p[1] + p[2]: dmg = 1
        return sites, dmg

    def rollout(s, sites, act_left, exp_left, rng, first=None, horizon=40):
        v = 0.0; acts = 0
        while act_left > 0 and exp_left > 0 and acts < horizon:
            if s.dist(sites) == 0: return v + W_SUCCESS
            cmd = first if first is not None else s.base(sites, act_left, exp_left); first = None
            if cmd is None: break
            sites, dmg = s.apply(sites, cmd, rng); act_left -= 1; exp_left -= cmd[2]; acts += 1
            v -= W_EXPOSURE * cmd[2] + W_ACTION
            if dmg:
                if TERMINAL_DAMAGE: return v - W_DAMAGE
                v -= W_DAMAGE
        return v + (W_SUCCESS if s.dist(sites) == 0 else 0.0)


class RolloutPolicy:
    def __init__(s, M=24, seed=0): s.M, s.seed = M, seed; s.rng = np.random.default_rng(seed)

    def reset(s): s.rng = np.random.default_rng(s.seed)

    def __call__(s, obs):
        m = Model(obs); legal = np.flatnonzero(obs["action_mask"]); si_sites = np.flatnonzero(obs["si_at_site"])
        # slot order = persistent Si order; recover each slot's site from the action decoding
        atom_at = obs["atom_at_site"]; slot_sites = np.array(sorted(si_sites, key=lambda x: atom_at[x]))
        act_left, exp_left = int(obs["budget"][0]), int(obs["budget"][1]); best = None
        for a in legal:
            i, d, dose = decode_action(int(a))
            vals = [m.rollout(slot_sites, act_left, exp_left, s.rng, first=(i, d, dose)) for _ in range(s.M)]
            sc = (np.mean(vals), -dose, -int(a))
            if best is None or sc > best[0]: best = (sc, int(a))
        return best[1]

"""Exact small-scale laboratory for sequential search over populations.

Model (lab formalisation of the abstract of arXiv:2612.41060; only the
abstract was read, so the paper's Gittins-index proof, the necessary and
sufficient condition for p* = alpha and its closed-form bounds on p* are
not reproduced):

* Infinitely many populations, each good with prior probability alpha.
* Bernoulli observations: a good population succeeds with probability a,
  a bad one with probability 1 - a (headline case alpha = 1/2, a = 3/4).
* After s successes and f failures the posterior odds are
  (alpha / (1 - alpha)) * r^(s - f) with r = a / (1 - a), so the state
  of a sampled population is the single integer d = s - f.
* Problem 1: sample until some posterior reaches a threshold
  (d >= D), minimising the expected number of samples.
* Problem 2: each sample costs 1; stop and accept a population for
  reward R if it is good.  The candidate optimal policy never returns
  to a discarded population: discard d < 0 (posterior below alpha),
  sample 0 <= d < D*, accept d >= D*.

Everything is exact rational arithmetic (fractions.Fraction).  A general
finite-outcome observation model (densities f for good, g for bad) is
included for the finite-horizon greedy census.
"""

from fractions import Fraction as F
from functools import lru_cache

ALPHA = F(1, 2)
A = F(3, 4)


def posterior(d, alpha=ALPHA, a=A):
    """P(good | net score d) for Bernoulli(a) vs Bernoulli(1-a)."""
    odds = (alpha / (1 - alpha)) * (a / (1 - a)) ** d
    return odds / (1 + odds)


def predictive(d, alpha=ALPHA, a=A):
    """P(next observation is a success | net score d)."""
    p = posterior(d, alpha, a)
    return p * a + (1 - p) * (1 - a)


def solve_linear(rows):
    """Exact Gaussian elimination; rows are augmented [coeffs..., rhs]."""
    n = len(rows)
    m = [row[:] for row in rows]
    for c in range(n):
        piv = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[piv] = m[piv], m[c]
        pv = m[c][c]
        m[c] = [x / pv for x in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]


def expected_time_threshold(D, alpha=ALPHA, a=A):
    """Expected samples to reach d >= D under the discard-below-alpha
    policy (sample the active population while 0 <= d < D, discard it
    below 0 and start a fresh one), from a fresh start.

    Unknowns: E0 (fresh) and E(d) for 0 <= d < D.
    """
    if D == 0:
        return F(0)
    n = D + 1
    rows = [[F(0)] * (n + 1) for _ in range(n)]
    q0 = predictive(0, alpha, a)
    rows[0][0] = q0  # E0 - (1 - q0) E0 - q0 E(1) = 1
    if D >= 2:
        rows[0][2] = -q0
    rows[0][n] = F(1)
    for d in range(D):
        row = d + 1
        q = predictive(d, alpha, a)
        rows[row][row] = F(1)
        rows[row][n] = F(1)
        if d + 1 < D:
            rows[row][d + 2] -= q
        if d - 1 >= 0:
            rows[row][d] -= 1 - q
        else:
            rows[row][0] -= 1 - q
    return solve_linear(rows)[0]


def threshold_value(R, D, alpha=ALPHA, a=A):
    """Value of the never-return threshold policy that accepts at d >= D.

    Acceptance happens at a deterministic d = D, so the expected reward
    is R * posterior(D); subtract the expected sampling cost.
    """
    return posterior(D, alpha, a) * R - expected_time_threshold(D, alpha, a)


def best_threshold(R, alpha=ALPHA, a=A, d_max=14):
    """Best D in [0, d_max] for the threshold policy; returns (D, value)."""
    vals = [(D, threshold_value(R, D, alpha, a)) for D in range(d_max + 1)]
    return max(vals, key=lambda t: t[1])


def transition_R(D, alpha=ALPHA, a=A):
    """Reward R at which accepting at D + 1 starts to beat accepting at D."""
    b = expected_time_threshold(D + 1, alpha, a) - expected_time_threshold(D, alpha, a)
    p = posterior(D + 1, alpha, a) - posterior(D, alpha, a)
    return b / p


def r_crit(alpha=ALPHA, a=A):
    """Closed form for the D = 0 -> 1 transition (p* = alpha boundary).

    b_1 = 1 / q0 with q0 the fresh predictive success probability, and
    posterior(1) - alpha = alpha (1 - alpha) (2a - 1) / q0, so the q0
    cancels: R_crit = 1 / (alpha (1 - alpha) (2a - 1)).
    """
    return 1 / (alpha * (1 - alpha) * (2 * a - 1))


def threshold_state_values(R, D, alpha=ALPHA, a=A):
    """(V0, [V(0), ..., V(D-1)]) solving the threshold policy equations."""
    if D == 0:
        return alpha * R, []
    n = D + 1
    rows = [[F(0)] * (n + 1) for _ in range(n)]
    q0 = predictive(0, alpha, a)
    rows[0][0] = q0
    if D >= 2:
        rows[0][2] = -q0
        rows[0][n] = F(-1)
    else:
        rows[0][n] = F(-1) + q0 * R * posterior(1, alpha, a)
    for d in range(D):
        row = d + 1
        q = predictive(d, alpha, a)
        rows[row][row] = F(1)
        rows[row][n] = F(-1)
        if d + 1 < D:
            rows[row][d + 2] -= q
        else:
            rows[row][n] += q * R * posterior(D, alpha, a)
        if d - 1 >= 0:
            rows[row][d] -= 1 - q
        else:
            rows[row][0] -= 1 - q
    x = solve_linear(rows)
    return x[0], x[1:]


def bellman_certificate(R, D, alpha=ALPHA, a=A):
    """Check the threshold value function against the Bellman equation
    V(d) = max(accept R p_d, sample -1 + q V(d+1) + (1-q) V(d-1),
               restart V0, quit 0)
    for d in [-3, 8], with V(d) = V0 for d < 0 (discard) and
    V(d) = R p_d for d >= D (accept).  Returns (ok, margins dict).
    """
    v0, vs = threshold_state_values(R, D, alpha, a)

    def vall(d):
        if d < 0:
            return v0
        if d < D:
            return vs[d]
        return R * posterior(d, alpha, a)

    def sample_val(d):
        q = predictive(d, alpha, a)
        return -1 + q * vall(d + 1) + (1 - q) * vall(d - 1)

    ok = True
    for d in range(-3, 9):
        best = max(R * posterior(d, alpha, a), sample_val(d), v0, F(0))
        if vall(d) != best:
            ok = False
    margins = {
        "discard_margin": v0 - sample_val(-1),
        "accept_margin_at_D": R * posterior(D, alpha, a) - sample_val(D),
    }
    if D >= 1:
        margins["sample_margin_at_Dminus1"] = (
            sample_val(D - 1) - R * posterior(D - 1, alpha, a)
        )
    return ok, margins


def stick_cycle(D, L, alpha=ALPHA, a=A):
    """Stick with one population until d = D (hit) or d = -L (discard),
    then restart fresh.  Returns (P(hit in a cycle), E[cycle length],
    E[total samples]) by renewal: E[total] = E[cycle] / P(hit).
    """
    ds = list(range(-L + 1, D))
    idx = {d: i for i, d in enumerate(ds)}
    n = len(ds)

    def solve(rhs_top, rhs_bot, const):
        rows = [[F(0)] * (n + 1) for _ in range(n)]
        for d in ds:
            i = idx[d]
            q = predictive(d, alpha, a)
            rows[i][i] = F(1)
            rows[i][n] = const
            if d + 1 == D:
                rows[i][n] += q * rhs_top
            else:
                rows[i][idx[d + 1]] -= q
            if d - 1 == -L:
                rows[i][n] += (1 - q) * rhs_bot
            else:
                rows[i][idx[d - 1]] -= 1 - q
        return solve_linear(rows)[idx[0]]

    hit = solve(F(1), F(0), F(0))
    cycle = solve(F(0), F(0), F(1))
    return hit, cycle, cycle / hit


def hit_probability_no_discard(D, alpha=ALPHA, a=A):
    """P(one population ever reaches d = D) by the posterior martingale:
    E[p_tau] = alpha with p_tau = posterior(D) on a hit and 0 otherwise
    (a bad population drifts to -infinity), so P = alpha / posterior(D).
    The expected hitting time is infinite whenever this is < 1.
    """
    return alpha / posterior(D, alpha, a)


# ---------------------------------------------------------------------------
# Finite-horizon dynamic programs over multisets of sampled populations.
# State: sorted tuple of d values (Bernoulli) or posteriors (general).
# A fresh population is always available.
# ---------------------------------------------------------------------------

def _bernoulli_dp(D):
    @lru_cache(maxsize=None)
    def value(state, t):
        if state and max(state) >= D:
            return F(1)
        if t == 0:
            return F(0)
        best = F(-1)
        for c in set(state) | {None}:
            cc = 0 if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            q = predictive(cc)
            v = q * value(tuple(sorted(base + [cc + 1])), t - 1) + (
                1 - q
            ) * value(tuple(sorted(base + [cc - 1])), t - 1)
            best = max(best, v)
        return best

    def action_value(state, t, c):
        cc = 0 if c is None else c
        base = list(state)
        if c is not None:
            base.remove(c)
        q = predictive(cc)
        return q * value(tuple(sorted(base + [cc + 1])), t - 1) + (
            1 - q
        ) * value(tuple(sorted(base + [cc - 1])), t - 1)

    return value, action_value


def finite_horizon_bernoulli(D, T, policy="optimal"):
    """P(reach d >= D within T samples) from a fresh start.

    Policies: optimal (full DP), greedy (sample a population with the
    largest d, fresh if all d < 0), lowest (sample the smallest d),
    fresh (always a new population).
    """
    if policy == "optimal":
        value, _ = _bernoulli_dp(D)
        return value((), T)

    @lru_cache(maxsize=None)
    def val(state, t):
        if state and max(state) >= D:
            return F(1)
        if t == 0:
            return F(0)
        if policy == "greedy":
            c = max(state) if state and max(state) >= 0 else None
        elif policy == "lowest":
            c = min(state) if state else None
        elif policy == "fresh":
            c = None
        else:
            raise ValueError(policy)
        cc = 0 if c is None else c
        base = list(state)
        if c is not None:
            base.remove(c)
        q = predictive(cc)
        return q * val(tuple(sorted(base + [cc + 1])), t - 1) + (1 - q) * val(
            tuple(sorted(base + [cc - 1])), t - 1
        )

    return val((), T)


def greedy_census_bernoulli(D, T):
    """Among all states reachable within T samples (under any actions),
    count those where the greedy action is strictly suboptimal for the
    finite-horizon hit probability.  Returns (states, suboptimal).
    """
    value, action_value = _bernoulli_dp(D)
    seen = set()
    stack = [((), T)]
    states = 0
    suboptimal = 0
    while stack:
        state, t = stack.pop()
        if (state, t) in seen or t == 0:
            continue
        seen.add((state, t))
        if state and max(state) >= D:
            continue
        states += 1
        greedy_c = max(state) if state and max(state) >= 0 else None
        if action_value(state, t, greedy_c) < value(state, t):
            suboptimal += 1
        for c in set(state) | {None}:
            cc = 0 if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            stack.append((tuple(sorted(base + [cc + 1])), t - 1))
            stack.append((tuple(sorted(base + [cc - 1])), t - 1))
    return states, suboptimal


def unrestricted_value(R, T):
    """Finite-horizon Problem 2 with no restrictions: state is the
    multiset of sampled d values; actions are quit (0), accept the best
    sampled or a fresh population, or sample any population / a fresh
    one at cost 1.  At t = 0 only accept/quit remain.
    """

    @lru_cache(maxsize=None)
    def value(state, t):
        best = max(F(0), R * ALPHA)
        if state:
            best = max(best, R * posterior(max(state)))
        if t == 0:
            return best
        for c in set(state) | {None}:
            cc = 0 if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            q = predictive(cc)
            v = -1 + q * value(tuple(sorted(base + [cc + 1])), t - 1) + (
                1 - q
            ) * value(tuple(sorted(base + [cc - 1])), t - 1)
            best = max(best, v)
        return best

    return value((), T)


def unrestricted_census(R, T):
    """Count reachable states (t >= 1) where sampling a population with
    d < 0 (posterior below alpha, i.e. returning to a discarded one) is
    an optimal action.  Returns (states, sample_below_optimal).
    """

    @lru_cache(maxsize=None)
    def value(state, t):
        best = max(F(0), R * ALPHA)
        if state:
            best = max(best, R * posterior(max(state)))
        if t == 0:
            return best
        for c in set(state) | {None}:
            cc = 0 if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            q = predictive(cc)
            v = -1 + q * value(tuple(sorted(base + [cc + 1])), t - 1) + (
                1 - q
            ) * value(tuple(sorted(base + [cc - 1])), t - 1)
            best = max(best, v)
        return best

    def action_value(state, t, c):
        cc = 0 if c is None else c
        base = list(state)
        if c is not None:
            base.remove(c)
        q = predictive(cc)
        return -1 + q * value(tuple(sorted(base + [cc + 1])), t - 1) + (
            1 - q
        ) * value(tuple(sorted(base + [cc - 1])), t - 1)

    seen = set()
    stack = [((), T)]
    states = 0
    below = 0
    while stack:
        state, t = stack.pop()
        if (state, t) in seen or t == 0:
            continue
        seen.add((state, t))
        states += 1
        best = value(state, t)
        for c in set(state) | {None}:
            if isinstance(c, int) and c < 0 and action_value(state, t, c) == best:
                below += 1
            cc = 0 if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            stack.append((tuple(sorted(base + [cc + 1])), t - 1))
            stack.append((tuple(sorted(base + [cc - 1])), t - 1))
    return states, below


def threshold_truncated(R, D, T):
    """Threshold policy (accept d >= D, discard d < 0) truncated at
    horizon T; at t = 0 accept the better of the active and a fresh
    population.  Used to expose the finite-horizon end effect.
    """

    @lru_cache(maxsize=None)
    def fresh(t):
        if D == 0 or t == 0:
            return R * ALPHA
        return -1 + predictive(0) * active(1, t - 1) + (1 - predictive(0)) * fresh(t - 1)

    @lru_cache(maxsize=None)
    def active(d, t):
        if d >= D:
            return R * posterior(d)
        if t == 0:
            return max(R * posterior(d), R * ALPHA)
        q = predictive(d)
        down = active(d - 1, t - 1) if d - 1 >= 0 else fresh(t - 1)
        return -1 + q * active(d + 1, t - 1) + (1 - q) * down

    return fresh(T)


def general_finite_horizon(f, g, alpha, delta, T):
    """Problem 1 with general finite-outcome densities: good populations
    emit outcome i with probability f[i], bad with g[i].  State is the
    multiset of posteriors.  Returns dict with the optimal and greedy
    (sample a highest-posterior population, fresh if all below alpha)
    probabilities of reaching posterior >= delta within T samples from
    a fresh start, plus a census of reachable states where the greedy
    action is strictly suboptimal for this finite-horizon criterion.
    """

    def transitions(p):
        out = []
        for fi, gi in zip(f, g):
            pr = p * fi + (1 - p) * gi
            if pr > 0:
                out.append((pr, p * fi / pr))
        return out

    @lru_cache(maxsize=None)
    def value(state, t):
        if state and max(state) >= delta:
            return F(1)
        if t == 0:
            return F(0)
        best = F(-1)
        for c in set(state) | {None}:
            p = alpha if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            v = sum(
                pr * value(tuple(sorted(base + [p2])), t - 1)
                for pr, p2 in transitions(p)
            )
            best = max(best, v)
        return best

    def action_value(state, t, c):
        p = alpha if c is None else c
        base = list(state)
        if c is not None:
            base.remove(c)
        return sum(
            pr * value(tuple(sorted(base + [p2])), t - 1)
            for pr, p2 in transitions(p)
        )

    @lru_cache(maxsize=None)
    def greedy(state, t):
        if state and max(state) >= delta:
            return F(1)
        if t == 0:
            return F(0)
        c = max(state) if state and max(state) >= alpha else None
        p = alpha if c is None else c
        base = list(state)
        if c is not None:
            base.remove(c)
        return sum(
            pr * greedy(tuple(sorted(base + [p2])), t - 1)
            for pr, p2 in transitions(p)
        )

    seen = set()
    stack = [((), T)]
    states = 0
    suboptimal = 0
    while stack:
        state, t = stack.pop()
        if (state, t) in seen or t == 0:
            continue
        seen.add((state, t))
        if state and max(state) >= delta:
            continue
        states += 1
        greedy_c = max(state) if state and max(state) >= alpha else None
        if action_value(state, t, greedy_c) < value(state, t):
            suboptimal += 1
        for c in set(state) | {None}:
            p = alpha if c is None else c
            base = list(state)
            if c is not None:
                base.remove(c)
            for _, p2 in transitions(p):
                stack.append((tuple(sorted(base + [p2])), t - 1))

    return {
        "optimal": value((), T),
        "greedy": greedy((), T),
        "states": states,
        "greedy_suboptimal_states": suboptimal,
    }

"""Benchmark tables for popsearch-lab (exact rational arithmetic).

Run: python3 -m benchmarks.bench
"""

import time
from fractions import Fraction as F

from popsearch.core import (
    bellman_certificate,
    best_threshold,
    expected_time_threshold,
    finite_horizon_bernoulli,
    general_finite_horizon,
    greedy_census_bernoulli,
    hit_probability_no_discard,
    posterior,
    predictive,
    r_crit,
    stick_cycle,
    threshold_truncated,
    threshold_value,
    transition_R,
    unrestricted_census,
    unrestricted_value,
)


def fmt(x, digits=6):
    return f"{float(x):.{digits}f}"


def table1():
    print("== 1. Posterior and predictive success probability by net score d")
    print("   alpha = 1/2, good Bernoulli(3/4), bad Bernoulli(1/4)")
    for d in range(-3, 7):
        print(f"   d={d:+d}  p_d={posterior(d)} ({fmt(posterior(d))})"
              f"  q_d={predictive(d)} ({fmt(predictive(d))})")


def table2():
    print("== 2. Problem 1 finite horizon: P(reach d >= D within T samples)")
    for D in [2, 3]:
        for T in [4, 6, 8, 10, 12]:
            opt = finite_horizon_bernoulli(D, T, "optimal")
            greedy = finite_horizon_bernoulli(D, T, "greedy")
            lowest = finite_horizon_bernoulli(D, T, "lowest")
            print(f"   D={D} T={T:2d}  optimal={fmt(opt)}  greedy={fmt(greedy)}"
                  f"  equal={opt == greedy}  lowest={fmt(lowest)}")
    for D, T in [(2, 10), (3, 12)]:
        states, sub = greedy_census_bernoulli(D, T)
        print(f"   census D={D} T={T}: {states} reachable states,"
              f" greedy strictly suboptimal in {sub}")


def table3():
    print("== 3. Expected samples to reach d >= D (discard below alpha)")
    b = [expected_time_threshold(D) for D in range(11)]
    for D in range(1, 11):
        print(f"   D={D:2d}  E[T]={b[D]} ({fmt(b[D], 4)})"
              f"  increment={fmt(b[D] - b[D - 1], 4)}"
              f"  p_D={fmt(posterior(D))}")
    print("   increments decrease towards 2 = 1/(2a-1) at a = 3/4")


def table4():
    print("== 4. Ablation: stick with one population, discard only at d = -L")
    for D in [2, 3]:
        for L in [1, 2, 3, 4, 6, 10]:
            hit, cycle, total = stick_cycle(D, L)
            print(f"   D={D} L={L:2d}  P(hit/cycle)={fmt(hit, 4)}"
                  f"  E[cycle]={fmt(cycle, 4)}  E[total]={total} ({fmt(total, 4)})")
        print(f"   D={D} never discard: P(ever hit)="
              f"{hit_probability_no_discard(D)}"
              f" ({fmt(hit_probability_no_discard(D), 4)}), E[T] infinite")
    print("   identity checked in tests: E[total] = b_D (L + D)/(D + 1)")


def table5():
    print("== 5. Problem 2 threshold values V_D(R) = p_D R - b_D")
    for R in [F(5), F(8), F(12), F(20), F(50), F(100)]:
        vals = [(D, threshold_value(R, D)) for D in range(7)]
        best_d, best_v = best_threshold(R)
        print(f"   R={R}  best D*={best_d}  p*={posterior(best_d)}"
              f"  V0={best_v} ({fmt(best_v, 4)})")
        print("        " + "  ".join(f"D{D}:{fmt(v, 3)}" for D, v in vals))


def table6():
    print("== 6. Transition rewards R where D* increments (p* jumps)")
    for D in range(8):
        r = transition_R(D)
        ratio = transition_R(D + 1) / r if D < 7 else None
        print(f"   D {D}->{D + 1}: R={r} ({fmt(r, 4)})"
              f"  p* {fmt(posterior(D), 4)} -> {fmt(posterior(D + 1), 4)}"
              + (f"  ratio to next={fmt(ratio, 4)}" if ratio else ""))
    print("   p* = alpha iff R <= 8; ratios dip once then increase"
          " towards 3 (the likelihood ratio), so D* grows like log_3 R")


def table7():
    print("== 7. Bellman certificate for the threshold value function")
    for R in [F(5), F(8), F(12), F(20), F(50), F(100)]:
        D, v0 = best_threshold(R)
        ok, margins = bellman_certificate(R, D)
        line = (f"   R={R} D*={D} V0={fmt(v0, 4)} certificate_ok={ok}"
                f" discard_margin={margins['discard_margin']}"
                f" accept_margin_at_D*={fmt(margins['accept_margin_at_D'], 4)}")
        if "sample_margin_at_Dminus1" in margins:
            line += (f" sample_margin_at_D*-1="
                     f"{fmt(margins['sample_margin_at_Dminus1'], 4)}")
        print(line)


def table8():
    print("== 8. Unrestricted finite-horizon Problem 2 vs fixed threshold")
    for R in [F(5), F(12), F(20), F(50)]:
        for T in [6, 8, 10]:
            opt = unrestricted_value(R, T)
            thr = max((threshold_truncated(R, D, T), D) for D in range(6))
            print(f"   R={R} T={T:2d}  optimal={fmt(opt)}"
                  f"  best fixed threshold D={thr[1]} {fmt(thr[0])}"
                  f"  gap={fmt(opt - thr[0])}"
                  f"  infinite-horizon V0={fmt(best_threshold(R)[1])}")
    states, below = unrestricted_census(F(20), 8)
    print(f"   census R=20 T=8: {states} reachable states, sampling a"
          f" below-alpha population optimal in {below}")


def table9():
    print("== 9. General densities, Problem 1 finite horizon (greedy census)")
    cases = [
        ("3-outcome asymmetric, alpha=1/2, delta=9/10",
         [F(1, 2), F(1, 3), F(1, 6)], [F(1, 6), F(1, 4), F(7, 12)],
         F(1, 2), F(9, 10)),
        ("3-outcome asymmetric, alpha=1/4, delta=4/5",
         [F(1, 2), F(1, 3), F(1, 6)], [F(1, 6), F(1, 4), F(7, 12)],
         F(1, 4), F(4, 5)),
        ("3-outcome LR 4/1/1/4, alpha=1/2, delta=9/10",
         [F(4, 7), F(2, 7), F(1, 7)], [F(1, 7), F(2, 7), F(4, 7)],
         F(1, 2), F(9, 10)),
        ("5-outcome geometric, alpha=1/2, delta=9/10",
         [F(x, 31) for x in [1, 2, 4, 8, 16]],
         [F(x, 31) for x in [16, 8, 4, 2, 1]], F(1, 2), F(9, 10)),
    ]
    for name, f, g, alpha, delta in cases:
        for T in [6, 8]:
            res = general_finite_horizon(f, g, alpha, delta, T)
            print(f"   {name} T={T}: optimal={fmt(res['optimal'])}"
                  f" greedy={fmt(res['greedy'])}"
                  f" equal={res['optimal'] == res['greedy']}"
                  f" states={res['states']}"
                  f" greedy_suboptimal_states={res['greedy_suboptimal_states']}")


def table10():
    print("== 10. Ablation over alpha and signal strength a")
    print("    R_crit = 1/(alpha(1-alpha)(2a-1)) is the p* = alpha boundary")
    for alpha in [F(1, 4), F(1, 2), F(3, 4)]:
        for a in [F(3, 5), F(3, 4), F(9, 10)]:
            rc = r_crit(alpha, a)
            d20, v20 = best_threshold(F(20), alpha, a)
            d50, v50 = best_threshold(F(50), alpha, a)
            print(f"   alpha={alpha} a={a}  R_crit={rc} ({fmt(rc, 3)})"
                  f"  R=20: D*={d20} p*={fmt(posterior(d20, alpha, a), 4)}"
                  f" V0={fmt(v20, 3)}"
                  f"  R=50: D*={d50} p*={fmt(posterior(d50, alpha, a), 4)}"
                  f" V0={fmt(v50, 3)}")


def main():
    start = time.time()
    for table in [table1, table2, table3, table4, table5,
                  table6, table7, table8, table9, table10]:
        table()
        print()
    print(f"total {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()

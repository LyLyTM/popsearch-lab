import unittest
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


class TestPosterior(unittest.TestCase):
    def test_posterior_values(self):
        self.assertEqual(posterior(0), F(1, 2))
        self.assertEqual(posterior(1), F(3, 4))
        self.assertEqual(posterior(2), F(9, 10))
        self.assertEqual(posterior(-1), F(1, 4))
        self.assertEqual(posterior(-2), F(1, 10))

    def test_predictive_values(self):
        self.assertEqual(predictive(0), F(1, 2))
        self.assertEqual(predictive(1), F(5, 8))
        self.assertEqual(predictive(-1), F(3, 8))

    def test_posterior_martingale(self):
        for d in range(-4, 6):
            q = predictive(d)
            self.assertEqual(q * posterior(d + 1) + (1 - q) * posterior(d - 1),
                             posterior(d))


class TestExpectedTime(unittest.TestCase):
    def test_expected_times(self):
        expected = [F(0), F(2), F(24, 5), F(52, 7), F(400, 41), F(726, 61)]
        for D, b in enumerate(expected):
            self.assertEqual(expected_time_threshold(D), b)

    def test_increments_decrease_to_two(self):
        b = [expected_time_threshold(D) for D in range(10)]
        incr = [b[i + 1] - b[i] for i in range(9)]
        self.assertTrue(all(x > 2 for x in incr[1:]))
        self.assertTrue(all(incr[i] > incr[i + 1] for i in range(1, 8)))

    def test_stick_formula(self):
        # E[total] for discard at -L equals b_D * (L + D) / (D + 1).
        for D in [1, 2, 3, 4]:
            for L in [1, 2, 3, 5, 8]:
                _, _, total = stick_cycle(D, L)
                self.assertEqual(
                    total, expected_time_threshold(D) * F(L + D, D + 1))

    def test_stick_L1_is_threshold_policy(self):
        for D in [1, 2, 3]:
            self.assertEqual(stick_cycle(D, 1)[2], expected_time_threshold(D))

    def test_no_discard_hit_probability(self):
        self.assertEqual(hit_probability_no_discard(1), F(2, 3))
        self.assertEqual(hit_probability_no_discard(2), F(5, 9))
        self.assertEqual(hit_probability_no_discard(3), F(14, 27))


class TestThresholdPolicy(unittest.TestCase):
    def test_values(self):
        self.assertEqual(threshold_value(F(10), 1), F(11, 2))
        self.assertEqual(threshold_value(F(20), 2), F(66, 5))
        self.assertEqual(threshold_value(F(50), 3), F(571, 14))
        self.assertEqual(threshold_value(F(100), 4), F(3650, 41))

    def test_best_threshold(self):
        self.assertEqual(best_threshold(F(5))[0], 0)
        self.assertEqual(best_threshold(F(8))[0], 0)  # tie with D = 1
        self.assertEqual(best_threshold(F(12))[0], 1)
        self.assertEqual(best_threshold(F(20))[0], 2)
        self.assertEqual(best_threshold(F(50))[0], 3)
        self.assertEqual(best_threshold(F(100))[0], 4)

    def test_transitions(self):
        self.assertEqual(transition_R(0), F(8))
        self.assertEqual(transition_R(1), F(56, 3))
        self.assertEqual(transition_R(2), F(368, 9))
        self.assertEqual(transition_R(3), F(2672, 27))

    def test_r_crit_closed_form(self):
        self.assertEqual(r_crit(), F(8))
        self.assertEqual(r_crit(F(1, 4), F(3, 4)), F(32, 3))
        self.assertEqual(r_crit(F(3, 4), F(3, 4)), F(32, 3))
        self.assertEqual(r_crit(F(1, 2), F(3, 5)), F(20))
        self.assertEqual(r_crit(F(1, 2), F(9, 10)), F(5))
        for alpha in [F(1, 4), F(1, 3), F(1, 2), F(3, 4)]:
            for a in [F(3, 5), F(3, 4), F(9, 10)]:
                self.assertEqual(transition_R(0, alpha, a), r_crit(alpha, a))

    def test_bellman_certificate(self):
        for R in [F(5), F(8), F(12), F(20), F(50), F(100)]:
            D, _ = best_threshold(R)
            ok, margins = bellman_certificate(R, D)
            self.assertTrue(ok, f"R={R} D={D}")
            # Sampling a discarded population loses exactly the unit cost:
            # both successors have value V0.
            self.assertEqual(margins["discard_margin"], F(1))

    def test_transition_ratio_tends_to_three(self):
        ratios = [transition_R(D + 1) / transition_R(D) for D in range(8)]
        self.assertTrue(all(F(2) < r < F(3) for r in ratios))
        # The first ratio dips (7/3 -> 46/21), then ratios increase to 3.
        self.assertGreater(ratios[0], ratios[1])
        self.assertTrue(all(ratios[i] < ratios[i + 1] for i in range(1, 7)))


class TestFiniteHorizon(unittest.TestCase):
    def test_greedy_equals_optimal_bernoulli(self):
        for D in [1, 2, 3]:
            for T in [4, 6, 8, 10]:
                self.assertEqual(finite_horizon_bernoulli(D, T, "optimal"),
                                 finite_horizon_bernoulli(D, T, "greedy"))

    def test_known_values(self):
        self.assertEqual(finite_horizon_bernoulli(1, 4, "optimal"), F(15, 16))
        self.assertEqual(finite_horizon_bernoulli(2, 4, "optimal"), F(155, 256))
        self.assertEqual(finite_horizon_bernoulli(3, 4, "optimal"), F(21, 64))

    def test_fresh_and_lowest_are_worse(self):
        opt = finite_horizon_bernoulli(2, 8, "optimal")
        self.assertEqual(finite_horizon_bernoulli(2, 8, "fresh"), F(0))
        self.assertLess(finite_horizon_bernoulli(2, 8, "lowest"), opt)

    def test_greedy_census_bernoulli(self):
        states, suboptimal = greedy_census_bernoulli(3, 10)
        self.assertGreater(states, 1000)
        self.assertEqual(suboptimal, 0)

    def test_unrestricted_never_samples_below_alpha(self):
        states, below = unrestricted_census(F(20), 8)
        self.assertGreater(states, 0)
        self.assertEqual(below, 0)

    def test_unrestricted_vs_threshold_end_effect(self):
        # Small R: finite-horizon optimum equals the threshold policy.
        self.assertEqual(unrestricted_value(F(5), 8), F(5, 2))
        # Larger R: deadline adaptation beats any fixed threshold, but
        # stays below the infinite-horizon value.
        opt = unrestricted_value(F(20), 10)
        best_thr = max(threshold_truncated(F(20), D, 10) for D in range(6))
        self.assertGreater(opt, best_thr)
        self.assertLess(opt, threshold_value(F(20), 2))


class TestGeneralDensities(unittest.TestCase):
    def test_three_outcome_asymmetric_alpha_half(self):
        f = [F(1, 2), F(1, 3), F(1, 6)]
        g = [F(1, 6), F(1, 4), F(7, 12)]
        res = general_finite_horizon(f, g, F(1, 2), F(9, 10), 6)
        self.assertEqual(res["optimal"], res["greedy"])

    def test_three_outcome_alpha_quarter_greedy_gap(self):
        # Finite-horizon hit probability is not the paper's criterion:
        # with alpha = 1/4 the greedy action is strictly suboptimal in
        # some reachable states and even from a fresh start.
        f = [F(1, 2), F(1, 3), F(1, 6)]
        g = [F(1, 6), F(1, 4), F(7, 12)]
        res = general_finite_horizon(f, g, F(1, 4), F(4, 5), 6)
        self.assertLess(res["greedy"], res["optimal"])
        self.assertGreater(res["greedy_suboptimal_states"], 0)

    def test_five_outcome_geometric(self):
        f = [F(x, 31) for x in [1, 2, 4, 8, 16]]
        g = [F(x, 31) for x in [16, 8, 4, 2, 1]]
        res = general_finite_horizon(f, g, F(1, 2), F(9, 10), 6)
        self.assertEqual(res["optimal"], res["greedy"])


if __name__ == "__main__":
    unittest.main()

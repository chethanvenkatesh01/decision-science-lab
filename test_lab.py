import unittest

from lab import Costs, evaluate, quantity_mean, quantity_quantile, run, synthetic_demand


class NewsvendorTests(unittest.TestCase):
    def test_quantile_discrete(self):
        self.assertEqual(quantity_quantile([0, 3, 9, 9], .5), 3)
        self.assertEqual(quantity_quantile([0, 3, 9, 9], .75), 9)

    def test_invalid(self):
        for c in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Costs(c, 1)
        with self.assertRaises(ValueError):
            quantity_quantile([], .5)
        with self.assertRaises(ValueError):
            quantity_quantile([2], 0)

    def test_cost_accounting(self):
        outcome = evaluate(5, [3, 5, 8], Costs(4, 2))
        self.assertAlmostEqual(outcome.mean_cost, 16/3)
        self.assertAlmostEqual(outcome.mean_absolute_error, 5/3)
        self.assertAlmostEqual(outcome.shortage_rate, 1/3)

    def test_quantile_minimizes_empirical_cost(self):
        train = [1, 1, 3, 4, 8, 13]
        for costs in (Costs(1, 1), Costs(5, 1), Costs(1, 3)):
            q = quantity_quantile(train, costs.fractile)
            minimum = min(evaluate(k, train, costs).mean_cost for k in range(14))
            self.assertAlmostEqual(evaluate(q, train, costs).mean_cost, minimum)

    def test_independent_reproducible_scenarios(self):
        self.assertEqual(synthetic_demand(7, 10), synthetic_demand(7, 10))
        self.assertNotEqual(synthetic_demand(7, 10), synthetic_demand(8, 10))
        self.assertEqual(run(7, 20, 30), run(7, 20, 30))
        self.assertEqual(len(run(7, 20, 30)["rows"]), 24)

    def test_quantile_uses_no_test_inputs(self):
        result = run(42, 90, 20)
        for ratio in (1, 3, 5):
            selected = [r["quantity"] for r in result["rows"]
                        if r["policy"] == "cost_quantile"
                        and r["costs"]["shortage"] == ratio
                        and r["costs"]["surplus"] == 1]
            self.assertEqual(len(set(selected)), 1)


if __name__ == "__main__":
    unittest.main()

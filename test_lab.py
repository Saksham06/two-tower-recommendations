import unittest
import run


class Checks(unittest.TestCase):
    def test_time(self):
        a, b = run.split([(i//2, 1, i) for i in range(10)])
        self.assertLess(max(t for t, _, _ in a), min(t for t, _, _ in b))

    def test_independent_towers(self):
        import torch
        net = run.Towers(3, 4)
        self.assertEqual(tuple(net(torch.arange(3), torch.arange(4)).shape), (3,4))

    def test_bandit(self):
        from bandit import compare
        self.assertEqual(compare(5), compare(5))

    def test_cold_start_and_unreachable_titles(self):
        import torch
        scores = torch.arange(21).float().reshape(1, 21)
        popularity = torch.arange(21, 0, -1).float()
        items = {100 + i: i for i in range(21)}
        result = run.evaluate_policy(scores, popularity, {7: 0}, items,
                                     {0: {0}}, {7: {120, 999}, 8: {100}})
        self.assertEqual(result["returning_recall20"], .5)
        self.assertEqual(result["new_recall20"], 1.)
        self.assertEqual(result["all_recall20"], .75)
        self.assertEqual(result["distinct_recommended"], 21)

    def test_short_catalog_never_returns_seen_items(self):
        import torch
        self.assertEqual(run.rank(torch.ones(4), {0, 2}), [1, 3])
        self.assertEqual(run.rank(torch.ones(2), {0, 1}), [])

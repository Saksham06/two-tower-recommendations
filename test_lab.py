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

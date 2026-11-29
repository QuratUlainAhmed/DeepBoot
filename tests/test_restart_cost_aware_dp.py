import unittest

from dp import DeepBoot


class InfoStub(object):
    def __init__(self, num_restarts, age, restart_cost_seconds, cost_fn,
                 max_replicas=4):
        self.num_restarts = num_restarts
        self.age = age
        self.restart_cost_seconds = restart_cost_seconds
        self.rescale_cost_fn = cost_fn
        self.max_replicas = max_replicas
        self.speedup_fn = lambda num_nodes, num_replicas: float(num_replicas)


class RestartCostAwareDPTest(unittest.TestCase):
    def _values(self, policy, info, prev):
        captured = {}

        def fake_dp(ws, vs, m):
            captured["vs"] = vs
            return [0] * (len(ws) - 1)

        policy.max_value_dp = fake_dp
        policy.replicas2allocation = lambda **kw: {}
        policy._get_speedup = lambda inf, w: inf.speedup_fn(1, w)
        policy.allocate_elastic(prev, {"job": info}, {0: 4})
        return captured["vs"][1]

    def test_default_keeps_constant_penalty(self):
        info = InfoStub(10, 1000, 100, lambda w: 100)
        values = self._values(DeepBoot(), info, {"job": [0, 0]})
        factor = (1000 - 10 * 10) / (1000 + 10)
        self.assertAlmostEqual(values[0], 1 * factor)
        self.assertEqual(values[1], 2.0)  # unchanged allocation, no penalty

    def test_enabled_uses_job_cost(self):
        policy = DeepBoot()
        policy.restart_cost_aware = True
        info = InfoStub(10, 1000, 30, lambda w: 50)
        values = self._values(policy, info, {"job": [0, 0]})
        self.assertAlmostEqual(values[0], 1 * (1000 - 300) / (1000 + 50))
        self.assertEqual(values[1], 2.0)


if __name__ == "__main__":
    unittest.main()

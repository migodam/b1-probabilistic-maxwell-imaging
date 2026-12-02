"""Small regression checks for the independent evaluator and pairing code."""

import unittest

import numpy as np
from scipy.ndimage import binary_fill_holes

from physics_contract import dense_block, independent_currents, VolumeGreen
from score_campaign import aspect_ratio, OfflineReplay, topology
from summarize_campaign import aggregate_units, bootstrap


class IndependentAudit(unittest.TestCase):
    def test_forward_and_adjoint(self):
        rng = np.random.default_rng(241)
        shape = (4, 3)
        n = np.prod(shape)
        k = rng.normal(size=(8, 6)) + 1j * rng.normal(size=(8, 6))
        k *= .014
        op = VolumeGreen(k, shape)
        mat = dense_block(k, shape, np.arange(n))
        x = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
        np.testing.assert_allclose(op.apply(x), mat @ x, atol=1e-14)
        np.testing.assert_allclose(op.adjoint(x), mat.conj().T @ x, atol=1e-14)
        chi = rng.uniform(.05, .8, size=n) * (1 + .05j)
        sol, _ = independent_currents(chi.real, x, op, .05)
        expected = np.linalg.solve(np.eye(n) - chi[:, None] * mat, chi[:, None] * x)
        np.testing.assert_allclose(sol, expected, atol=1e-13)

    def test_native_loss_gradient(self):
        rng = np.random.default_rng(164)
        shape = np.array([3, 3])
        n = np.prod(shape)
        k = .02 * (rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
        def complex_noise(size):
            return rng.normal(size=size) + 1j * rng.normal(size=size)
        mask = np.ones((5, 4), bool)
        mask[1, 3] = False
        mask[2, 2] = False
        y = np.where(mask, complex_noise(mask.shape), 0.)
        obs = {"Y": y, "mask": mask, "S": complex_noise((5, n)), "B": complex_noise((n, 4)),
               "loss": .05, "delta": .1, "shape": shape, "kernel0": k}
        replay = OfflineReplay(obs, {})
        initial = np.array([.3, 0., 0., .6, .5, .2, .1, .9, 0.])
        grad = replay.loss_gradient(initial)
        for d in np.eye(n):
            expected = (replay.predict(initial + 1e-6*d)[0]["phi"] -
                        replay.predict(initial - 1e-6*d)[0]["phi"]) / 2e-6
            np.testing.assert_allclose(grad @ d, expected, atol=1e-7)

    def test_cluster_and_topology(self):
        ring = np.zeros((7, 7), dtype=bool)
        ring[1:6, 1:6] = True
        ring[2:5, 2:5] = False
        self.assertEqual(topology(ring), (1, 1))
        self.assertEqual(topology(binary_fill_holes(ring)), (1, 0))
        self.assertAlmostEqual(aspect_ratio(ring), 1)
        cases = [{"id": "a", "unit": "geom-A"}, {"id": "b", "unit": "geom-A"},
                 {"id": "c", "unit": "geom-B"}]
        units = aggregate_units(cases, {"a": 1., "b": 0., "c": 0.})
        self.assertEqual(units, {"geom-A": .5, "geom-B": 0.})
        self.assertEqual(bootstrap("toy", units)["mean"], .25)


if __name__ == "__main__":
    unittest.main()

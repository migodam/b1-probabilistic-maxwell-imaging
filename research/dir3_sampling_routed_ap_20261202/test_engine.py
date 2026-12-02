"""Small algebra fixtures for arbitrary training masks and qualified selection."""

from dataclasses import replace
import unittest

import numpy as np

from engine import (ARMS, EngineSettings, TrainingObservation, _Physical, _Timer,
                    _embed_seed_current, run_arm, run_common_corrector, run_sampling)
from router import fourier_mask, from_fourier, receiver_space
from samplers import SAMPLERS, sampling_maps


def fixture():
    rng = np.random.default_rng(781)
    shape = (6, 6)
    n, r, s = 36, 8, 6

    def random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    S = random((r, n)) * 0.05
    E = np.exp(1j * rng.normal(size=(n, s)))
    G = random((n, n)) * 0.013
    mask = np.ones((r, s), dtype=bool)
    mask[:2, :3] = mask[4:6, 3:] = False
    m = np.zeros(n)
    m[[8, 9, 15]] = [0.7, 1.0, 0.6]
    chi = m[:, None] * (1 + 0.025j)
    j = np.linalg.solve(np.eye(n) - chi * G, chi * E)
    y = S @ j
    y[~mask] = np.nan
    obs = TrainingObservation(S, E, y, mask, lambda j: G @ j,
                              lambda u: G.conj().T @ u, shape, loss=0.025)
    return obs, m, j, G


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.obs, self.m, self.j, self.G = fixture()
        self.settings = replace(EngineSettings(), max_steps=9, audit_stride=3,
                                pr_reset_stride=3, route_rank=3, dbim_steps=2,
                                dbim_inner_steps=5, fourier_radii=(1, 2, 3))

    def test_masked_operators_and_derivatives(self):
        obs, m = self.obs, self.m
        operator = _Physical(obs, self.settings, _Timer(8, None))
        state = operator.state(m)
        np.testing.assert_allclose(state.current, self.j, atol=1e-8)
        self.assertLess(state.error, 1e-8)
        np.testing.assert_allclose(state.data, obs.Y, atol=1e-8)
        rng = np.random.default_rng(41)
        dm = rng.random(len(m))
        test = rng.normal(size=obs.Y.shape) + 1j * rng.normal(size=obs.Y.shape)
        tangent = operator.jvp(m, state, dm)
        adjoint = operator.jtp(m, state, test)
        np.testing.assert_allclose(np.vdot(test, tangent).real, adjoint @ dm, atol=1e-8)
        step = 1e-5
        finite = (operator.state(m + step * dm).data - state.data) / step
        np.testing.assert_allclose(tangent, finite, atol=1e-4)

    def test_embedding_same_affine_space(self):
        obs = self.obs
        timer = _Timer(8, None)
        anchor, groups = receiver_space(obs, 0.10, timer)
        frequency = fourier_mask(obs.shape, 2)
        projected = _embed_seed_current(self.j, anchor, obs.shape, frequency, groups, timer)
        for group in groups:
            nfreq = np.count_nonzero(frequency)
            fft_columns = from_fourier(np.eye(nfreq), obs.shape, frequency)
            basis = np.column_stack((group.visible, group.weak(fft_columns)))
            target = self.j[:, group.cols] - anchor[:, group.cols]
            ref = basis @ np.linalg.lstsq(basis, target, rcond=1e-8)[0]
            np.testing.assert_allclose(projected[:, group.cols] - anchor[:, group.cols], ref, atol=1e-10)

    def test_all_arms_and_strict_selection(self):
        obs, settings = self.obs, self.settings
        maps, details = sampling_maps(obs.S, obs.E, obs.Y, obs.mask)
        self.assertEqual(tuple(maps), SAMPLERS)
        self.assertEqual(details["measured_entries"], np.count_nonzero(obs.mask))
        self.assertTrue(all(np.isfinite(x).all() for x in maps.values()))
        sampled = run_sampling(obs, settings=settings, budget_seconds=6)
        self.assertEqual(tuple(sampled.initializer["indicator_maps"]), SAMPLERS)
        self.assertGreater(sampled.initializer["finite_candidate_count"], 0)
        self.assertLess(sampled.training_relative_sse, 1)
        for arm in (*ARMS, "air_ap_control"):
            with self.subTest(arm=arm):
                result = run_arm(obs, arm, settings=settings, budget_seconds=6)
                self.assertLessEqual(max(result.candidate_wall), 6)
                self.assertAlmostEqual(result.training_relative_sse, min(result.candidate_rel_sse))
                self.assertTrue(np.all(result.selected_data[~obs.mask] == 0))
                if arm in ("air_ap", "init_ap", "air_ap_control"):
                    self.assertEqual(result.counts["ap_steps"], 3)
                    fractions = [item["state_to_route_fraction"] for item in result.history
                                 if item["event"] == "routed_ap"]
                    self.assertTrue(all(0 <= f <= 1 + 1e-12 for f in fractions))
                if arm in ("air_pr_reset", "init_pr_reset", "air_ap", "init_ap"):
                    self.assertEqual(result.counts["periodic_pr_resets"], 3)
                if arm in ("soft_cie", "init_no_ap"):
                    self.assertNotIn("periodic_pr_resets", result.counts)
        result = run_common_corrector(obs, sampled.selected_m, settings=settings, steps=2, budget_seconds=6)
        self.assertLessEqual(result.training_relative_sse, sampled.training_relative_sse + 1e-10)

    def test_no_data_no_false_nonair_seed(self):
        obs = replace(self.obs, Y=np.zeros(self.obs.Y.shape))
        result = run_sampling(obs, settings=self.settings, budget_seconds=6)
        self.assertEqual(result.initializer["status"], "air")
        self.assertFalse(np.any(result.selected_m))


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from permeaflow.diffusion import hummer_diffusion          # noqa: E402
from permeaflow.isd import integrate_isd, peff_from_profiles  # noqa: E402
from permeaflow.wham import select_ground_state, wham      # noqa: E402

RNG = np.random.default_rng(3)
BETA = 1.0 / (0.008314462618 * 310.15)


def true_pmf(z):
    return 10.0 * np.exp(-(z / 0.9) ** 2) - 4.0 * np.exp(-((z - 2.2) / 0.45) ** 2)


class TestWham(unittest.TestCase):
    def test_recovers_known_pmf(self):
        centers = np.arange(0.0, 4.51, 0.25)
        k = 300.0
        grid = np.linspace(-0.3, 4.8, 4001)
        samples = []
        for c in centers:
            logp = -BETA * (true_pmf(grid) + 0.5 * k * (grid - c) ** 2)
            p = np.exp(logp - logp.max())
            cdf = np.cumsum(p)
            cdf /= cdf[-1]
            samples.append(np.interp(RNG.random(20000), cdf, grid))
        out = wham(samples, centers, k, zero_z_gt_nm=3.5)
        z, pmf = out["z_nm"], out["pmf_kj_mol"]
        truth = true_pmf(z)
        truth = truth - truth[z > 3.5].mean()
        mask = (z >= 0.1) & (z <= 4.4)
        rms = float(np.sqrt(np.mean((pmf[mask] - truth[mask]) ** 2)))
        self.assertLess(rms, 0.5, f"RMS WHAM = {rms:.3f} kJ/mol")
        self.assertLess(out["residual_kj_mol"], 1e-6)

    def test_ground_state_selection(self):
        samples = np.arange(10.0)
        states = np.array([0, 1, 0, 2, 0, 1, 0, 0, 3, 0])
        ground, info = select_ground_state(samples, states, 0)
        self.assertEqual(info["n_ground"], 6)
        self.assertEqual(len(ground), 6)
        with self.assertRaises(ValueError):
            select_ground_state(samples, np.ones(10, dtype=int), 0)


class TestDiffusion(unittest.TestCase):
    def test_hummer_recovers_ar1(self):
        var, tau_true, dt = 0.00258, 8.0, 1.0
        phi = np.exp(-dt / tau_true)
        noise = RNG.normal(0, np.sqrt(var * (1 - phi ** 2)), 200000)
        x = np.empty(200000)
        x[0] = noise[0]
        for i in range(1, len(x)):
            x[i] = phi * x[i - 1] + noise[i]
        out = hummer_diffusion(x, dt_ps=dt, discard_samples=2000)
        d_true = var / tau_true * 1.0e-2
        self.assertLess(abs(out["d_primary_cm2_s"] / d_true - 1), 0.25)
        self.assertLess(abs(out["d_sensitivity_cm2_s"] / d_true - 1), 0.35)


class TestIsd(unittest.TestCase):
    def setUp(self):
        self.z = np.linspace(0.0, 4.5, 451)
        self.f = true_pmf(self.z)
        self.d = np.full_like(self.z, 1.0e-5)

    def test_symmetry_factor_applied_exactly_once(self):
        half = integrate_isd(self.z, self.f, self.z, self.d, half_bilayer=True)
        full = integrate_isd(self.z, self.f, self.z, self.d, half_bilayer=False)
        # Se o fator 2 fosse aplicado duas vezes, esta razao seria 4 ou 1.
        self.assertAlmostEqual(
            half["resistance_total_s_per_cm"] / full["resistance_total_s_per_cm"],
            2.0, places=12)
        self.assertAlmostEqual(half["peff_cm_s"] * 2.0, full["peff_cm_s"], places=12)
        self.assertEqual(half["symmetry_factor"], 2.0)

    def test_flat_profiles_analytic(self):
        out = integrate_isd(self.z, np.zeros_like(self.z), self.z, self.d,
                            interval_nm=(0.0, 4.5), half_bilayer=True)
        # R_total = 2 * L_meia / D ; P = D / (2 L_meia)
        expected = 1.0e-5 / (2 * 4.5e-7)
        self.assertAlmostEqual(out["peff_cm_s"] / expected, 1.0, places=6)
        dec = out["decomposition"]
        self.assertAlmostEqual(dec["A_F"], 1.0, places=6)
        self.assertAlmostEqual(dec["A_D"], 1.0, places=6)
        self.assertAlmostEqual(dec["Gamma"], 1.0, places=6)

    def test_decomposition_exact_factorization(self):
        d = 1.6e-5 * (0.05 + 0.95 / (1 + np.exp(-(self.z - 2.6) / 0.35)))
        out = integrate_isd(self.z, self.f, self.z, d, interval_nm=(0.05, 4.45))
        dec = out["decomposition"]
        length_cm = (4.45 - 0.05) * 1.0e-7
        rebuilt = length_cm / dec["D_ref_cm2_s"] * dec["A_F"] * dec["A_D"] * dec["Gamma"]
        self.assertAlmostEqual(rebuilt / out["resistance_half_s_per_cm"], 1.0, places=6)
        self.assertGreater(dec["A_F"], 1.0)
        self.assertGreater(dec["A_D"], 1.0)

    def test_uncertainty_from_profiles(self):
        profiles = [self.f, self.f + 0.5, self.f - 0.5]
        out = peff_from_profiles(self.z, profiles, self.z, self.d)
        self.assertEqual(out["n_profiles"], 3)
        self.assertGreater(out["peff_sd_cm_s"], 0)


if __name__ == "__main__":
    unittest.main()


class TestUncappedDefault(unittest.TestCase):
    def test_default_has_no_50ps_cap(self):
        rng = np.random.default_rng(3)
        x = np.cumsum(rng.normal(0, 0.01, 20000))
        x = x - np.linspace(x[0], x[-1], len(x))
        out = hummer_diffusion(x, dt_ps=2.0)
        self.assertIsNone(out["primary_max_lag_ps"])
        capped = hummer_diffusion(x, dt_ps=2.0, primary_max_lag_ps=50.0)
        self.assertEqual(capped["primary_max_lag_ps"], 50.0)

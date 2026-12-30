import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from permeaflow import gates  # noqa: E402

RNG = np.random.default_rng(7)


class TestP1(unittest.TestCase):
    def test_missing_smiles_fails(self):
        r = gates.p1_identity(None)
        self.assertEqual(r.verdict, gates.FAIL)
        self.assertIn("SMILES declarado ausente", r.message)

    def test_without_rdkit_production_fails_analysis_warns(self):
        if gates._rdkit()[0] is not None:
            self.skipTest("RDKit presente neste ambiente")
        prod = gates.p1_identity("CCO", mode="production")
        self.assertEqual(prod.verdict, gates.FAIL)
        self.assertIn("identidade nao verificada", prod.message)
        ana = gates.p1_identity("CCO", mode="analysis")
        self.assertEqual(ana.verdict, gates.WARN)
        self.assertFalse(ana.details["identity_verified"])

    def test_with_rdkit_roundtrip(self):
        if gates._rdkit()[0] is None:
            self.skipTest("RDKit ausente neste ambiente")
        ok = gates.p1_identity("CCO", structure_smiles="OCC")
        self.assertEqual(ok.verdict, gates.PASS)
        bad = gates.p1_identity("CCO", structure_smiles="CCN")
        self.assertEqual(bad.verdict, gates.FAIL)
        stereo = gates.p1_identity("F[C@@H](Cl)Br", structure_smiles="FC(Cl)Br")
        self.assertEqual(stereo.verdict, gates.FAIL)
        self.assertIn("Estereoquimica indefinida", stereo.message)


class TestP2(unittest.TestCase):
    def test_pass(self):
        r = gates.p2_microstate(0.98, 0.0, 0.001, predictor_declared="externo X")
        self.assertEqual(r.verdict, gates.PASS)

    def test_fraction_without_decision_fails(self):
        r = gates.p2_microstate(0.5, -1.0, -1.0, predictor_declared="externo X")
        self.assertEqual(r.verdict, gates.FAIL)
        self.assertIn("multiplos microestados", r.message)

    def test_fraction_with_decision_passes(self):
        r = gates.p2_microstate(0.5, -1.0, -1.0, True, "externo X")
        self.assertEqual(r.verdict, gates.PASS)

    def test_charge_mismatch_fails(self):
        r = gates.p2_microstate(1.0, 0.0, -0.5, predictor_declared="externo X")
        self.assertEqual(r.verdict, gates.FAIL)
        self.assertIn("Carga da topologia", r.message)


class TestP3(unittest.TestCase):
    def test_pass_warn_fail(self):
        self.assertEqual(gates.p3_penalties([("a", 3.0)]).verdict, gates.PASS)
        self.assertEqual(gates.p3_penalties([("a", 30.0)]).verdict, gates.WARN)
        r = gates.p3_penalties([("diedro X", 92.5)])
        self.assertEqual(r.verdict, gates.FAIL)
        self.assertIn("diedro X", r.message)

    def test_fail_with_justification_warns(self):
        r = gates.p3_penalties([("diedro X", 92.5)],
                               justification="aceito como limitacao declarada")
        self.assertEqual(r.verdict, gates.WARN)

    def test_missing_term_fails(self):
        r = gates.p3_penalties([("a", 1.0)], missing_terms=["improprio Y"])
        self.assertEqual(r.verdict, gates.FAIL)


class TestP4(unittest.TestCase):
    def test_pass_and_fail(self):
        ok = gates.p4_system({"POPC": 80, "SOL": 10}, {"POPC": 80, "SOL": 10}, 0.0)
        self.assertEqual(ok.verdict, gates.PASS)
        bad = gates.p4_system({"POPC": 80}, {"POPC": 79}, 0.0)
        self.assertEqual(bad.verdict, gates.FAIL)
        charged = gates.p4_system({"POPC": 80}, {"POPC": 80}, 1.0)
        self.assertEqual(charged.verdict, gates.FAIL)


class TestP5(unittest.TestCase):
    def test_overlap_formula_bounds(self):
        edges = np.arange(-1, 3.01, 0.05)
        a = RNG.normal(0, 0.1, 20000)
        same = gates.overlap_coefficient(a, RNG.normal(0, 0.1, 20000), edges)
        far = gates.overlap_coefficient(a, RNG.normal(2, 0.1, 20000), edges)
        self.assertGreater(same, 0.9)
        self.assertLess(far, 0.01)

    def test_gate_pass_and_fail(self):
        edges = np.arange(-1, 4.01, 0.05)
        good = [RNG.normal(c, 0.12, 8000) for c in (0.0, 0.25, 0.5)]
        self.assertEqual(gates.p5_overlap(good, edges).verdict, gates.PASS)
        bad = [RNG.normal(c, 0.05, 8000) for c in (0.0, 1.0)]
        r = gates.p5_overlap(bad, edges)
        self.assertEqual(r.verdict, gates.FAIL)
        self.assertIn("janela intermediaria", r.message)


class TestP6(unittest.TestCase):
    def test_pass(self):
        r = gates.p6_convergence(0.4, [200.0, 300.0], 1.34)
        self.assertEqual(r.verdict, gates.PASS)
        self.assertTrue(r.details["headline_peff_allowed"])

    def test_inconclusive_suppresses_headline(self):
        r = gates.p6_convergence(0.4, [200.0], 3.1)
        self.assertEqual(r.verdict, gates.INCONCLUSIVE)
        self.assertFalse(r.details["headline_peff_allowed"])
        self.assertIn("sem P_eff de manchete", r.message)

    def test_ess(self):
        white = RNG.normal(0, 1, 20000)
        self.assertGreater(gates.ess_from_series(white), 10000)
        ar = np.cumsum(RNG.normal(0, 1, 20000))
        self.assertLess(gates.ess_from_series(ar), 2000)

    def test_replica_rmsd(self):
        z = np.linspace(0, 4.5, 100)
        out = gates.replica_rmsd([(z, np.zeros_like(z)), (z, np.ones_like(z))])
        self.assertAlmostEqual(out["mean"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

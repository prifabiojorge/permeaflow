"""Testes de falha das correcoes da R3 (parecer adversarial + reprodutor)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from permeaflow import cli, gates                      # noqa: E402
from permeaflow.audit import AuditTrail                # noqa: E402
from permeaflow.diffusion import (ground_state_segments,  # noqa: E402
                                  hummer_diffusion_from_states)
from permeaflow.isd import integrate_isd               # noqa: E402

RNG = np.random.default_rng(11)


class TestTrapzCompat(unittest.TestCase):
    def test_no_eager_trapz_default(self):
        # Regressao NumPy>=2.4: getattr(np, "trapezoid", np.trapz) avalia o
        # padrao sempre e quebra na importacao quando trapz some.
        src = Path(__file__).resolve().parents[1] / "src" / "permeaflow"
        for f in src.glob("*.py"):
            self.assertNotIn("getattr(np", f.read_text(), f.name)
        import permeaflow.diffusion as diffusion
        import permeaflow.isd as isd
        self.assertTrue(callable(diffusion._trapz))
        self.assertTrue(callable(isd._trapz))


class TestC1P6Empty(unittest.TestCase):
    def test_p6_without_criteria_is_inconclusive(self):
        r = gates.p6_convergence()
        self.assertEqual(r.verdict, gates.INCONCLUSIVE)
        self.assertFalse(r.details["headline_peff_allowed"])
        self.assertEqual(len(r.details["missing_criteria"]), 3)

    def test_p6_partial_criteria_is_inconclusive(self):
        r = gates.p6_convergence(ess_per_window=[500.0])
        self.assertEqual(r.verdict, gates.INCONCLUSIVE)
        self.assertFalse(r.details["headline_peff_allowed"])
        self.assertIn("ausente", r.message)


def _write_case(tmp: Path, pmf_shift=0.0, diffusion_values=None,
                diffusion_header=None, config_extra=None) -> Path:
    z = np.linspace(0, 4.5, 91)
    np.savetxt(tmp / "pmf.dat",
               np.column_stack([z, np.full_like(z, pmf_shift)]))
    values = np.full_like(z, 1.0) if diffusion_values is None else diffusion_values
    header = diffusion_header or ""
    with open(tmp / "diff.dat", "w", encoding="utf-8") as fh:
        if header:
            fh.write(header + "\n")
        np.savetxt(fh, np.column_stack([z, values]))
    config = {
        "run": {"name": "cli-test", "mode": "analysis"},
        "compound": {"smiles_declared": "CCO", "structure_smiles": "CCO"},
        "analysis": {"pmf_file": str(tmp / "pmf.dat"),
                     "diffusion_file": str(tmp / "diff.dat"),
                     "integration_nm": [0.0, 4.5]},
    }
    if config_extra:
        for key, val in config_extra.items():
            config.setdefault(key, {}).update(val) if isinstance(val, dict) \
                else config.update({key: val})
    cfg = tmp / "config.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    return cfg


def _analyze(tmp: Path, cfg: Path, run_name="run"):
    run = tmp / run_name
    code = cli.main(["analyze", "--config", str(cfg), "--run-dir", str(run)])
    results = json.loads((run / "report.json").read_text()) if code == 0 else None
    return code, run, results


class TestC1CliGatesAbsent(unittest.TestCase):
    def test_analyze_registers_absent_gates_and_suppresses_headline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = _write_case(tmp, config_extra={
                "analysis": {"diffusion_unit": "nm2_per_ns"}})
            code, run, results = _analyze(tmp, cfg)
            self.assertEqual(code, 0)
            verdicts = {g["gate"]: g["verdict"] for g in results["gates"]}
            self.assertEqual(sorted(verdicts),
                             ["P1", "P2", "P3", "P4", "P5", "P6", "P7"])
            for gate in ("P2", "P3", "P4", "P5", "P7"):
                self.assertEqual(verdicts[gate], gates.NOT_EXECUTED, gate)
            self.assertEqual(verdicts["P6"], gates.INCONCLUSIVE)
            self.assertFalse(results["headline_peff_allowed"])
            report = (run / "report.md").read_text()
            self.assertIn("not_executed", report)
            self.assertIn("suprimido", report)
            trail = [json.loads(line) for line in
                     (run / "audit.jsonl").read_text().splitlines()]
            gate_entries = [e for e in trail if e["event"].startswith("gate ")]
            self.assertEqual(len(gate_entries), 7)
            self.assertTrue(all(e["details"]["config_sha256"]
                                for e in gate_entries))
            self.assertEqual(results["config_sha256"],
                             gate_entries[0]["details"]["config_sha256"])


class TestC2UnitsZeroInterval(unittest.TestCase):
    def test_diffusion_unit_1e_minus5_cm2_per_s(self):
        # D = 1.0 na unidade 10^-5 cm^2/s equivale a 1 nm^2/ns = 1e-5 cm^2/s.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg_a = _write_case(tmp, config_extra={
                "analysis": {"diffusion_unit": "1e-5_cm2_per_s"}})
            _, _, res_a = _analyze(tmp, cfg_a, "run-a")
            cfg_b = _write_case(tmp, config_extra={
                "analysis": {"diffusion_unit": "nm2_per_ns"}})
            _, _, res_b = _analyze(tmp, cfg_b, "run-b")
            self.assertAlmostEqual(res_a["isd"]["peff_cm_s"],
                                   res_b["isd"]["peff_cm_s"], places=12)
            self.assertEqual(res_a["diffusion_factor_to_cm2_s"], 1.0e-5)

    def test_diffusion_unit_from_header_and_conflict_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = _write_case(tmp, diffusion_header="# z(nm) D_mean(10-5cm2/s)")
            code, _, results = _analyze(tmp, cfg)
            self.assertEqual(code, 0)
            self.assertEqual(results["diffusion_unit"], "1e-5_cm2_per_s")
            self.assertEqual(results["diffusion_unit_source"], "header")
            cfg_bad = _write_case(
                tmp, diffusion_header="# z(nm) D_mean(10-5cm2/s)",
                config_extra={"analysis": {"diffusion_unit": "cm2_per_s"}})
            with self.assertRaises(SystemExit):
                cli.main(["analyze", "--config", str(cfg_bad),
                          "--run-dir", str(tmp / "run-bad")])
            cfg_unknown = _write_case(tmp, config_extra={
                "analysis": {"diffusion_unit": "furlong2_per_fortnight"}})
            with self.assertRaises(SystemExit):
                cli.main(["analyze", "--config", str(cfg_unknown),
                          "--run-dir", str(tmp / "run-unknown")])

    def test_pmf_zero_normalization_shifted_pmf(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extra = {"analysis": {"diffusion_unit": "nm2_per_ns"}}
            _, _, base = _analyze(tmp, _write_case(tmp, 0.0, config_extra=extra),
                                  "run-base")
            _, _, shifted = _analyze(
                tmp, _write_case(tmp, 5.0, config_extra=extra), "run-shifted")
            self.assertAlmostEqual(base["isd"]["peff_cm_s"],
                                   shifted["isd"]["peff_cm_s"], places=12)
            self.assertAlmostEqual(shifted["pmf_zero"]["shift_kj_mol"], 5.0)
            self.assertAlmostEqual(
                shifted["isd"]["decomposition"]["A_F"], 1.0, places=6)

    def test_interval_outside_data_fails_without_clip(self):
        z = np.linspace(0, 4.5, 91)
        with self.assertRaises(ValueError) as ctx:
            integrate_isd(z, np.zeros_like(z), z, np.full_like(z, 1e-5),
                          interval_nm=(-1.0, 99.0))
        self.assertIn("nao e clipado", str(ctx.exception))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = _write_case(tmp, config_extra={
                "analysis": {"diffusion_unit": "nm2_per_ns",
                             "integration_nm": [-1.0, 99.0]}})
            with self.assertRaises(SystemExit):
                cli.main(["analyze", "--config", str(cfg),
                          "--run-dir", str(tmp / "run")])


class TestC3Segmentation(unittest.TestCase):
    def test_segments_are_contiguous_runs(self):
        z = np.arange(12.0)
        states = np.array([0, 0, 1, 0, 0, 0, 2, 0, 1, 1, 0, 0])
        segments, info = ground_state_segments(z, states, 0)
        self.assertEqual([len(s) for s in segments], [2, 3, 1, 2])
        self.assertEqual(info["n_segments"], 4)
        self.assertEqual(info["n_ground"], 8)
        np.testing.assert_array_equal(segments[1], [3.0, 4.0, 5.0])

    def test_segmented_hummer_recovers_ar1_with_excursions(self):
        var, tau_true, dt = 0.00258, 8.0, 1.0
        phi = np.exp(-dt / tau_true)
        n = 300000
        noise = RNG.normal(0, np.sqrt(var * (1 - phi ** 2)), n)
        x = np.empty(n)
        x[0] = noise[0]
        for i in range(1, n):
            x[i] = phi * x[i - 1] + noise[i]
        # Estados excitados em blocos: valores deslocados que contaminariam
        # a serie concatenada; a segmentacao os exclui sem cruzar fronteiras.
        states = np.zeros(n, dtype=int)
        contaminated = x.copy()
        for start in range(20000, n, 40000):
            states[start:start + 5000] = 3
            contaminated[start:start + 5000] += 0.5
        out = hummer_diffusion_from_states(contaminated, states, dt_ps=dt,
                                           discard_samples=2000)
        d_true = var / tau_true * 1.0e-2
        self.assertLess(abs(out["d_primary_cm2_s"] / d_true - 1), 0.25)
        self.assertGreater(out["segmentation"]["n_segments"], 3)
        self.assertLess(out["n_samples_used"], n)


class TestCheapHighs(unittest.TestCase):
    def test_p3_whitespace_justification_fails(self):
        r = gates.p3_penalties([("diedro X", 92.5)], justification="   ")
        self.assertEqual(r.verdict, gates.FAIL)

    def test_p2_fraction_out_of_range_fails(self):
        for fraction in (1.5, -0.1):
            r = gates.p2_microstate(fraction, 0.0, 0.0,
                                    predictor_declared="externo X")
            self.assertEqual(r.verdict, gates.FAIL)
            self.assertIn("[0, 1]", r.message)

    def test_p1_undefined_both_sides_does_not_approve_production(self):
        class FakeMol:
            def __init__(self, smiles):
                self.smiles = smiles

        class FakeChem:
            @staticmethod
            def MolFromSmiles(smiles):
                return FakeMol(smiles)

            @staticmethod
            def MolToInchiKey(mol):
                return "KEY-UNDEFINED"

            @staticmethod
            def MolToInchi(mol):
                return "InChI=1S/C1H1BrClF/c2-1(3)4/h1H"   # sem camada /t

            @staticmethod
            def FindMolChiralCenters(mol, includeUnassigned=False):
                return [(0, "?")] if "FC(Cl)Br" in mol.smiles else []

        with mock.patch.object(gates, "_rdkit", return_value=(FakeChem, None)):
            prod = gates.p1_identity("FC(Cl)Br", structure_smiles="FC(Cl)Br",
                                     mode="production")
            self.assertEqual(prod.verdict, gates.FAIL)
            self.assertIn("indefinida dos dois lados", prod.message)
            self.assertFalse(prod.details["identity_verified"])
            ana = gates.p1_identity("FC(Cl)Br", structure_smiles="FC(Cl)Br",
                                    mode="analysis")
            self.assertEqual(ana.verdict, gates.WARN)


class TestExampleRerunnable(unittest.TestCase):
    def test_predictions_idempotent_and_conflict_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            trail = AuditTrail(tmp)
            trail.write_predictions({"expected": "algo"})
            trail.write_predictions({"expected": "algo"})   # reexecucao identica
            with self.assertRaises(FileExistsError) as ctx:
                trail.write_predictions({"expected": "outra coisa"})
            self.assertIn("--run-dir", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

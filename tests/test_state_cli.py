import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from permeaflow import cli                       # noqa: E402
from permeaflow.audit import AuditTrail          # noqa: E402
from permeaflow.state import RunState, StateDivergence, sha256_file  # noqa: E402


class TestRunState(unittest.TestCase):
    def test_resume_skips_completed_and_aborts_on_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "window0.xtc"
            out.write_bytes(b"trajectory-bytes")
            state = RunState(tmp / "state.json")
            state.register("w0", "a" * 64, expected_frames=100, expected_time_ns=20.0)
            state.register("w1", "b" * 64, expected_frames=100, expected_time_ns=20.0)
            state.complete("w0", out, frames=100, time_ns=20.0)
            # Retomada: w0 concluido e pulado, w1 pendente.
            check = RunState(tmp / "state.json").verify_resume()
            self.assertEqual(check["completed"], ["w0"])
            self.assertEqual(check["pending"], ["w1"])
            # Reexecutar/sobrescrever item concluido e recusado.
            with self.assertRaises(StateDivergence):
                state.complete("w0", out, frames=100, time_ns=20.0)
            with self.assertRaises(StateDivergence):
                state.register("w0", "c" * 64, 100, 20.0)
            # Arquivo alterado apos conclusao aborta sem apagar.
            out.write_bytes(b"tampered")
            with self.assertRaises(StateDivergence):
                RunState(tmp / "state.json").verify_resume()
            self.assertTrue(out.exists())

    def test_truncated_item_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "w.xtc"
            out.write_bytes(b"partial")
            state = RunState(tmp / "state.json")
            state.register("w0", "a" * 64, expected_frames=100, expected_time_ns=20.0)
            with self.assertRaises(StateDivergence):
                state.complete("w0", out, frames=57, time_ns=11.4)
            self.assertEqual(state.verify_resume()["pending"], ["w0"])


class TestAuditTrail(unittest.TestCase):
    def test_trail_manifest_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            trail = AuditTrail(tmp)
            trail.record("audit", "gate P1", "warn", {"x": 1})
            entry = json.loads(Path(tmp, "audit.jsonl").read_text().strip())
            self.assertEqual(entry["verdict"], "warn")
            trail.write_predictions({"expected": "algo"})
            with self.assertRaises(FileExistsError):
                trail.write_predictions({"expected": "outra coisa"})
            manifest = trail.write_manifest([Path(tmp) / "audit.jsonl"])
            self.assertIn(sha256_file(Path(tmp) / "audit.jsonl"),
                          manifest.read_text())


class TestCli(unittest.TestCase):
    def _write_case(self, tmp: Path) -> Path:
        z = np.linspace(0, 4.5, 91)
        np.savetxt(tmp / "pmf.dat", np.column_stack([z, np.zeros_like(z)]))
        np.savetxt(tmp / "diff.dat", np.column_stack([z, np.full_like(z, 1.0)]))
        config = {
            "run": {"name": "cli-test", "mode": "analysis"},
            "compound": {"smiles_declared": "CCO", "structure_smiles": "CCO"},
            "analysis": {"pmf_file": str(tmp / "pmf.dat"),
                         "diffusion_file": str(tmp / "diff.dat"),
                         "diffusion_unit": "nm2_per_ns",
                         "integration_nm": [0.0, 4.5]},
        }
        cfg = tmp / "config.yaml"
        cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
        return cfg

    def test_audit_plan_analyze_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = self._write_case(tmp)
            run = tmp / "run"
            self.assertEqual(cli.main(["audit", "--config", str(cfg),
                                       "--run-dir", str(run)]), 0)
            self.assertEqual(cli.main(["plan", "--config", str(cfg),
                                       "--run-dir", str(run)]), 0)
            self.assertTrue((run / "predictions.yaml").exists())
            self.assertEqual(cli.main(["analyze", "--config", str(cfg),
                                       "--run-dir", str(run), "--dry-run"]), 0)
            self.assertFalse((run / "report.md").exists())
            self.assertEqual(cli.main(["analyze", "--config", str(cfg),
                                       "--run-dir", str(run)]), 0)
            report = (run / "report.md").read_text()
            self.assertIn("P_eff", report)
            self.assertEqual(cli.main(["report", "--run-dir", str(run)]), 0)

    def test_audit_production_without_identity_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = tmp / "config.yaml"
            cfg.write_text(yaml.safe_dump(
                {"run": {"mode": "production"}, "compound": {}}), encoding="utf-8")
            self.assertEqual(cli.main(["audit", "--config", str(cfg),
                                       "--run-dir", str(tmp / "run")]), 2)


if __name__ == "__main__":
    unittest.main()

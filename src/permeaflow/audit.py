"""Trilha de auditoria: audit.jsonl (acrescimo), manifesto, predicoes, relatorio."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import __version__
from .state import sha256_file


class AuditTrail:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "audit.jsonl"

    def record(self, module: str, event: str, verdict: str | None = None,
               details: dict | None = None) -> dict:
        entry = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                 "module": module, "event": event, "verdict": verdict,
                 "permeaflow_version": __version__, "details": details or {}}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def write_predictions(self, predictions: dict) -> Path:
        path = self.run_dir / "predictions.yaml"
        if path.exists():
            existing = yaml.safe_load(path.read_text(encoding="utf-8"))
            if existing == predictions:
                return path          # reexecucao identica: retomada idempotente
            raise FileExistsError(
                f"{path} ja existe com conteudo diferente: predicoes "
                "pre-producao nao sao sobrescritas. Use outro --run-dir para "
                "uma execucao nova ou apague o diretorio conscientemente.")
        path.write_text(yaml.safe_dump(predictions, sort_keys=False,
                                       allow_unicode=True), encoding="utf-8")
        return path

    def write_manifest(self, paths: list[str | Path]) -> Path:
        lines = []
        for p in paths:
            p = Path(p)
            if p.is_file():
                lines.append(f"{sha256_file(p)}  {p}")
        out = self.run_dir / "manifest.sha256"
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def render_report(results: dict) -> str:
    """Relatorio de auditoria em Markdown a partir do dicionario de resultados."""
    lines = ["# PermeaFlow audit report", ""]
    if results.get("config_sha256"):
        lines += [f"Config SHA-256: `{results['config_sha256']}`", ""]
    if results.get("pmf_zero"):
        pz = results["pmf_zero"]
        lines += [f"PMF zero: mean over z > {pz['threshold_nm']:g} nm subtracted "
                  f"(shift {pz['shift_kj_mol']:+.4f} kJ/mol, "
                  f"{pz['n_bulk_points']} bulk points).", ""]
    if results.get("diffusion_unit"):
        lines += [f"Diffusion unit: {results['diffusion_unit']} "
                  f"(factor to cm^2/s: {results['diffusion_factor_to_cm2_s']:g}, "
                  f"source: {results.get('diffusion_unit_source', 'config')}).", ""]
    if not results.get("identity_verified", True):
        lines += ["> **identidade nao verificada** — conferencia incompleta; ida e volta "
                  "nome-estrutura nao executada. Producao reprovada no P1.", ""]
    lines += ["## Gates", "", "| Gate | Verdict | Message |", "|---|---|---|"]
    for g in results.get("gates", []):
        lines.append(f"| {g['gate']} | {g['verdict']} | {g['message']} |")
    lines.append("")
    isd = results.get("isd")
    if isd:
        lines += ["## ISD result", ""]
        if results.get("headline_peff_allowed", True):
            lines.append(f"- P_eff = {isd['peff_cm_s']:.4e} cm/s "
                         f"(interval {isd['interval_nm'][0]:.4f}-{isd['interval_nm'][1]:.4f} nm, "
                         f"symmetry factor {isd['symmetry_factor']:g} applied once)")
        else:
            lines.append("- P_eff de manchete suprimido: veredito inconclusivo no P6. "
                         f"Valor nao convergido, apenas para registro: {isd['peff_cm_s']:.4e} cm/s")
        dec = isd["decomposition"]
        lines += [f"- Decomposition: A_F = {dec['A_F']:.3f}, A_D = {dec['A_D']:.3f}, "
                  f"Gamma = {dec['Gamma']:.3f} (D_ref = {dec['D_ref_cm2_s']:.3e} cm^2/s)",
                  f"- Core resistance fraction (z <= {isd['core_z_max_nm']} nm): "
                  f"{isd['core_fraction_z_le_0p5nm']:.3f}", ""]
    if results.get("peff_uncertainty") and results.get("headline_peff_allowed", False):
        u = results["peff_uncertainty"]
        lines += [f"- P_eff across {u['n_profiles']} profiles: mean {u['peff_mean_cm_s']:.4e} "
                  f"+/- {u['peff_sd_cm_s']:.2e} cm/s", ""]
    if results.get("predictions_vs_obtained"):
        lines += ["## Predictions vs obtained", ""]
        for row in results["predictions_vs_obtained"]:
            lines.append(f"- {row}")
        lines.append("")
    lines += ["## Limits (v1)", "",
              "Blocking audit + window planning + gated analysis. CGenFF "
              "parameterization and membrane building (CHARMM-GUI) are external "
              "steps audited by PermeaFlow, not automated by it.", ""]
    return "\n".join(lines)

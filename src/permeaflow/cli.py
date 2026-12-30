"""CLI unica do PermeaFlow: audit / plan / analyze / report.

--dry-run e o padrao seguro onde aplicavel: plan nunca executa nada pesado;
analyze com --dry-run valida entradas e imprime o plano sem escrever
resultado cientifico. Producao (submissao de janelas) nao existe na v1:
o escopo honesto e auditoria bloqueante + planejamento + analise com portoes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from . import __version__, gates
from .audit import AuditTrail, render_report
from .config import load_config
from .isd import integrate_isd, peff_from_profiles
from .state import sha256_file


def _read_two_columns(path: str | Path) -> np.ndarray:
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line[0] in "#@&":
            continue
        parts = line.split()
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    if len(rows) < 3:
        raise SystemExit(f"Dados numericos insuficientes em {path}")
    return np.array(sorted(rows))


DIFFUSION_UNITS = {          # unidade declarada -> fator para cm^2/s
    "cm2_per_s": 1.0,
    "1e-5_cm2_per_s": 1.0e-5,     # unidade real da camada publica (D em 10^-5 cm^2/s)
    "10-5_cm2_per_s": 1.0e-5,
    "nm2_per_ns": 1.0e-5,         # 1 nm^2/ns = 1e-14 cm^2 / 1e-9 s
}


def _detect_diffusion_unit(path: str | Path) -> str | None:
    """Le a unidade do cabecalho do arquivo de difusao, quando declarada."""
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[:20]:
        low = line.lower().replace(" ", "")
        if "10-5cm2/s" in low or "10^-5cm2/s" in low or "1e-5cm2/s" in low:
            return "1e-5_cm2_per_s"
        if "nm2/ns" in low:
            return "nm2_per_ns"
        if "cm2/s" in low:
            return "cm2_per_s"
    return None


def _resolve_diffusion_unit(config_unit: str | None, path: str | Path):
    """(unidade, fator, fonte). Conflito config x cabecalho para o fluxo."""
    header_unit = _detect_diffusion_unit(path)
    if config_unit is not None and config_unit not in DIFFUSION_UNITS:
        raise SystemExit(
            f"analysis.diffusion_unit desconhecida: {config_unit!r}. "
            f"Unidades aceitas: {sorted(DIFFUSION_UNITS)}.")
    if config_unit and header_unit and config_unit != header_unit:
        raise SystemExit(
            f"Unidade de difusao conflitante: config declara {config_unit!r}, "
            f"cabecalho de {path} declara {header_unit!r}. Corrija uma das "
            "declaracoes; unidade errada desloca o P_eff por ordens de magnitude.")
    unit = config_unit or header_unit
    if not unit:
        raise SystemExit("Declare analysis.diffusion_unit or provide a unit header.")
    source = "config" if config_unit else ("header" if header_unit else "default")
    return unit, DIFFUSION_UNITS[unit], source


def _normalize_pmf_zero(pmf: np.ndarray, threshold_nm: float):
    """Subtrai a media do PMF em z > limiar (bulk). Devolve (pmf, registro)."""
    bulk = pmf[pmf[:, 0] > threshold_nm, 1]
    if len(bulk) < 3:
        raise SystemExit(
            f"Zero do PMF nao aplicavel: apenas {len(bulk)} ponto(s) com "
            f"z > {threshold_nm:g} nm (minimo 3). Ajuste "
            "analysis.pmf_zero_z_gt_nm ou forneca PMF que cubra o bulk.")
    shift = float(np.mean(bulk))
    out = pmf.copy()
    out[:, 1] = out[:, 1] - shift
    return out, {"threshold_nm": float(threshold_nm), "shift_kj_mol": shift,
                 "n_bulk_points": int(len(bulk))}


def _config_sha256(config: dict) -> str | None:
    path = config.get("_config_path")
    return sha256_file(path) if path and Path(path).is_file() else None


def _complete_gate_list(results: list[gates.GateResult],
                        reasons: dict | None = None) -> list[gates.GateResult]:
    """P1-P7 todos presentes: nao executado entra como ausente, nao aprovado."""
    reasons = reasons or {}
    by_gate = {r.gate: r for r in results}
    return [by_gate.get(g) or gates.not_executed(
        g, reasons.get(g, "secao correspondente ausente na configuracao"))
        for g in ("P1", "P2", "P3", "P4", "P5", "P6", "P7")]


def _record_gates(trail: AuditTrail, module: str, results, config: dict) -> None:
    digest = _config_sha256(config)
    for r in results:
        details = dict(r.to_dict())
        details["config_sha256"] = digest
        trail.record(module, f"gate {r.gate}", r.verdict, details)


def _run_gates_from_config(config: dict) -> list[gates.GateResult]:
    results = []
    compound = config.get("compound", {})
    mode = config.get("run", {}).get("mode", "analysis")
    results.append(gates.p1_identity(
        compound.get("smiles_declared"),
        structure_smiles=compound.get("structure_smiles"),
        structure_path=compound.get("structure_path"),
        mode="production" if mode == "production" else "analysis"))
    micro = config.get("microstate")
    if micro:
        results.append(gates.p2_microstate(
            micro["fraction_dominant"], micro["formal_charge"],
            micro["topology_charge_sum"],
            micro.get("multiple_microstates_decision", False),
            micro.get("predictor_declared")))
    cgenff = config.get("cgenff", {})
    if cgenff.get("penalty_report"):
        results.append(gates.p3_penalties(
            gates.parse_cgenff_penalties(cgenff["penalty_report"]),
            missing_terms=cgenff.get("missing_terms"),
            justification=cgenff.get("justification"),
            warn_above=config["gates"]["cgenff_penalty_warn"],
            fail_above=config["gates"]["cgenff_penalty_fail"]))
    elif cgenff.get("missing_terms"):
        results.append(gates.p3_penalties([], missing_terms=cgenff["missing_terms"]))
    system = config.get("system")
    if system:
        results.append(gates.p4_system(system["expected_counts"],
                                       system["actual_counts"],
                                       system["net_charge"]))
    return results


def _print_gates(results) -> bool:
    failed = False
    for r in results:
        print(f"[{r.gate}] {r.verdict.upper()}: {r.message}")
        failed = failed or r.verdict == gates.FAIL
    return failed


def cmd_audit(args) -> int:
    config = load_config(args.config)
    results = _complete_gate_list(_run_gates_from_config(config), {
        "P5": "sem amostras por janela nesta etapa",
        "P6": "convergencia so e avaliada no analyze",
        "P7": "sem itens de execucao registrados nesta etapa"})
    failed = _print_gates(results)
    if not args.dry_run:
        trail = AuditTrail(args.run_dir)
        _record_gates(trail, "audit", results, config)
    return 2 if failed else 0


def cmd_plan(args) -> int:
    config = load_config(args.config)
    proto = config["protocol"]
    windows = proto.get("windows_nm", {})
    if "centers" in windows:
        n_windows = len(windows["centers"])
    else:
        n_windows = int(round((windows.get("from", 4.5) - windows.get("to", 0.0))
                              / windows.get("spacing", 0.1))) + 1
    total_ns = n_windows * proto["replicas"] * proto["ns_per_window"]
    print(f"Plano (dry-run, nada executado): {n_windows} janelas x "
          f"{proto['replicas']} replicas x {proto['ns_per_window']} ns = "
          f"{total_ns:g} ns de producao.")
    print("Portoes pre-producao que serao exigidos: P1 identidade, P2 microestado, "
          "P3 penalidades CGenFF, P4 sistema montado. Submissao de janelas nao "
          "existe na v1 (auditoria + planejamento + analise).")
    results = _complete_gate_list(_run_gates_from_config(config), {
        "P5": "sem amostras por janela nesta etapa",
        "P6": "convergencia so e avaliada no analyze",
        "P7": "sem itens de execucao registrados nesta etapa"})
    failed = _print_gates(results)
    if not args.dry_run:
        trail = AuditTrail(args.run_dir)
        _record_gates(trail, "plan", results, config)
        trail.write_predictions({
            "run": config["run"]["name"], "windows": n_windows,
            "replicas": proto["replicas"], "ns_per_window": proto["ns_per_window"],
            "total_ns": total_ns, "gates_thresholds": config["gates"],
            "config_sha256": _config_sha256(config)})
        trail.record("plan", "predictions written", None,
                     {"total_ns": total_ns, "config_sha256": _config_sha256(config)})
    return 2 if failed else 0


def cmd_analyze(args) -> int:
    config = load_config(args.config)
    analysis = config["analysis"]
    pmf_raw = _read_two_columns(analysis["pmf_file"])
    diff = _read_two_columns(analysis["diffusion_file"])
    unit, factor, unit_source = _resolve_diffusion_unit(
        analysis.get("diffusion_unit"), analysis["diffusion_file"])
    pmf, pmf_zero = _normalize_pmf_zero(
        pmf_raw, float(analysis.get("pmf_zero_z_gt_nm", 3.5)))
    interval = tuple(analysis["integration_nm"]) if analysis.get("integration_nm") else None
    kwargs = dict(convention=analysis.get("convention","standard"), temperature_k=config["protocol"]["temperature_k"],
                  interval_nm=interval,
                  half_bilayer=analysis.get("half_bilayer", True))
    if args.dry_run:
        print(f"Dry-run: integraria ISD em {interval} com PMF {analysis['pmf_file']} "
              f"(zero: media z > {pmf_zero['threshold_nm']:g} nm, deslocamento "
              f"{pmf_zero['shift_kj_mol']:+.4f} kJ/mol) e difusividade "
              f"{analysis['diffusion_file']} (unidade {unit}, fonte {unit_source}, "
              f"fator {factor:g} para cm^2/s). Nada escrito.")
        return 0
    gate_results = _run_gates_from_config(config)
    conv = config.get("convergence", {})
    windows = config["protocol"].get("windows_nm", {})
    count = len(windows.get("centers", [])) or conv.get("expected_windows")
    if not count and windows.get("spacing"):
        count = 1 + round(abs(windows["from"] - windows["to"]) / windows["spacing"])
    p6 = gates.p6_convergence(
        conv.get("half_rms_kj_mol"), conv.get("ess_per_window"),
        conv.get("replica_rmsd_mean_kj_mol"),
        expected_windows=count or -1,
        half_rms_max=config["gates"]["half_rms_max_kj_mol"],
        ess_min=config["gates"]["ess_min_per_window"],
        replica_rmsd_max=config["gates"]["replica_rmsd_max_kj_mol"])
    gate_results = _complete_gate_list(gate_results + [p6], {
        "P5": "sem amostras por janela na analise de perfis",
        "P7": "sem itens de execucao registrados nesta etapa"})
    trail = AuditTrail(args.run_dir)
    _record_gates(trail, "analyze", gate_results, config)
    failed = _print_gates(gate_results)
    if failed:
        print("Analise interrompida por portao reprovado.", file=sys.stderr)
        return 2
    try:
        isd = integrate_isd(pmf[:, 0], pmf[:, 1], diff[:, 0], diff[:, 1] * factor,
                            **kwargs)
    except ValueError as exc:
        raise SystemExit(f"Analise nao executada: {exc}")
    results = {"gates": [r.to_dict() for r in gate_results], "isd": isd,
               "identity_verified": gate_results[0].details.get("identity_verified", True),
               "headline_peff_allowed": p6.details["headline_peff_allowed"],
               "config_sha256": _config_sha256(config),
               "pmf_zero": pmf_zero,
               "diffusion_unit": unit, "diffusion_unit_source": unit_source,
               "diffusion_factor_to_cm2_s": factor}
    if analysis.get("pmf_replica_files"):
        profiles = []
        for path in analysis["pmf_replica_files"]:
            prof, _ = _normalize_pmf_zero(
                _read_two_columns(path), float(analysis.get("pmf_zero_z_gt_nm", 3.5)))
            profiles.append(np.interp(pmf[:, 0], prof[:, 0], prof[:, 1]))
        results["peff_uncertainty"] = peff_from_profiles(
            pmf[:, 0], profiles, diff[:, 0], diff[:, 1] * factor, **kwargs)
    trail.record("analyze", "isd integrated", None,
                 {"peff_cm_s": isd["peff_cm_s"],
                  "headline_peff_allowed": results["headline_peff_allowed"],
                  "config_sha256": results["config_sha256"],
                  "pmf_zero": pmf_zero, "diffusion_unit": unit,
                  "diffusion_unit_source": unit_source})
    (Path(args.run_dir) / "report.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    (Path(args.run_dir) / "report.md").write_text(render_report(results),
                                                  encoding="utf-8")
    trail.write_manifest([analysis["pmf_file"], analysis["diffusion_file"],
                          Path(args.run_dir) / "report.md",
                          Path(args.run_dir) / "report.json"])
    print(f"P_eff = {isd['peff_cm_s']:.4e} cm/s"
          + ("" if results["headline_peff_allowed"]
             else " (NAO convergido: sem manchete, ver P6)"))
    print(f"Relatorio em {args.run_dir}/report.md")
    return 0


def cmd_report(args) -> int:
    results = json.loads((Path(args.run_dir) / "report.json").read_text(encoding="utf-8"))
    text = render_report(results)
    if args.dry_run:
        print(text)
    else:
        (Path(args.run_dir) / "report.md").write_text(text, encoding="utf-8")
        print(f"Relatorio regenerado em {args.run_dir}/report.md")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="permeaflow",
                                     description="Audited PMF/ISD permeability pipeline")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [("audit", cmd_audit), ("plan", cmd_plan),
                       ("analyze", cmd_analyze), ("report", cmd_report)]:
        p = sub.add_parser(name)
        if name != "report":
            p.add_argument("--config", required=True)
        p.add_argument("--run-dir", default="runs/permeaflow-run")
        p.add_argument("--dry-run", action="store_true",
                       help="valida e imprime o plano sem escrever resultado")
        p.set_defaults(func=func)
    from .replay import run
    replay = sub.add_parser("replay", help="Historical diffusion comparison")
    replay.add_argument("--public", type=Path, help="Processed data directory")
    replay.add_argument("--raw", type=Path, help="Private directory with fontes/ and centros.csv")
    replay.add_argument("--demo", action="store_true")
    replay.add_argument("--run-dir", required=True, type=Path)
    replay.set_defaults(func=run, dry_run=False)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, SystemExit, KeyError, TypeError, yaml.YAMLError) as exc:
        if not args.dry_run:
            AuditTrail(args.run_dir).record(args.command, "input error", "fail", {"reason": str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())

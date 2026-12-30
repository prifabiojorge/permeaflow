#!/usr/bin/env python3
"""Exemplo executavel sintetico do PermeaFlow (sem HPC, sem GROMACS).

Gera janelas umbrella sinteticas a partir de um PMF conhecido, exercita
audit -> WHAM -> difusividade de Hummer -> ISD -> relatorio, e confere a
recuperacao do PMF e do P_eff sinteticos. Dados gerados no proprio exemplo;
nenhum dado cientifico real. Roda em segundos.

Uso:  python examples/synthetic_example.py [diretorio_saida]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from permeaflow import gates                       # noqa: E402
from permeaflow.audit import AuditTrail, render_report   # noqa: E402
from permeaflow.diffusion import diffusion_profile       # noqa: E402
from permeaflow.isd import integrate_isd                 # noqa: E402
from permeaflow.wham import select_ground_state, wham_bootstrap
from permeaflow.wham import wham as wham_solve  # noqa: E402

T_K = 310.15
BETA = 1.0 / (0.008314462618 * T_K)
K_FORCE = 1000.0          # kJ/mol/nm^2
CENTERS = np.arange(0.0, 4.51, 0.1)
RNG = np.random.default_rng(42)


def true_pmf(z: np.ndarray) -> np.ndarray:
    """PMF sintetico: minimo interfacial -4 kJ/mol, centro +10 kJ/mol."""
    return (10.0 * np.exp(-(z / 0.9) ** 2)
            - 4.0 * np.exp(-((z - 2.2) / 0.45) ** 2))


def true_diffusion(z: np.ndarray) -> np.ndarray:
    """D(z) sintetico em cm^2/s: lento na interface, rapido no bulk."""
    return 1.6e-5 * (0.05 + 0.95 / (1.0 + np.exp(-(z - 2.6) / 0.35)))


def sample_window(center: float, n: int = 12000) -> np.ndarray:
    edges = np.linspace(-0.3, 4.8, 4001)
    centers = 0.5 * (edges[:-1] + edges[1:])
    logp = -BETA * (true_pmf(centers) + 0.5 * K_FORCE * (centers - center) ** 2)
    p = np.exp(logp - logp.max())
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    cdf /= cdf[-1]
    return np.interp(RNG.random(n), cdf, edges)


def ar1_series(center: float, n: int = 20000, dt_ps: float = 1.0) -> np.ndarray:
    """Serie AR(1) com variancia RT/k e tau que reproduz D verdadeiro."""
    var = 1.0 / (BETA * K_FORCE)
    d_nm2_per_ps = true_diffusion(np.array([center]))[0] / 1.0e-2
    tau_ps = var / d_nm2_per_ps
    phi = np.exp(-dt_ps / tau_ps)
    from scipy.signal import lfilter
    noise = RNG.normal(0.0, np.sqrt(var * (1 - phi ** 2)), n)
    return center + lfilter([1.0], [1.0, -phi], noise)


def main(out_dir: str = "runs/synthetic-example") -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trail = AuditTrail(out)

    config = {
        "run": {"name": "synthetic-example", "mode": "analysis"},
        "compound": {"smiles_declared": "CCO", "structure_smiles": "CCO",
                     "systematic_name": "ethanol (synthetic example placeholder)"},
        "protocol": {"temperature_k": T_K, "replicas": 1, "ns_per_window": 20},
    }
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False),
                                     encoding="utf-8")
    trail.write_predictions({"expected": "WHAM recovers synthetic PMF within "
                                         "1.0 kJ/mol RMS; P_eff within factor 1.5 "
                                         "of the analytic synthetic value"})

    # --- audit (P1-P4) -------------------------------------------------------
    gate_results = [
        gates.p1_identity("CCO", structure_smiles="CCO", mode="analysis"),
        gates.p2_microstate(1.0, 0.0, 0.0, predictor_declared="synthetic: neutral"),
        gates.p3_penalties([("bond A-B", 3.0), ("angle A-B-C", 22.0)]),
        gates.p4_system({"POPC": 80, "SOL": 10000}, {"POPC": 80, "SOL": 10000}, 0.0),
    ]
    for r in gate_results:
        print(f"[{r.gate}] {r.verdict.upper()}: {r.message}")
        trail.record("audit", f"gate {r.gate}", r.verdict, r.to_dict())

    if any(r.verdict == gates.FAIL for r in gate_results):
        return 2

    # --- janelas sinteticas + selecao do estado fundamental ------------------
    samples, series = [], []
    for center in CENTERS:
        raw = sample_window(center)
        states = RNG.integers(0, 9, len(raw))     # temperagem simulada sintetica
        states[: len(raw) // 2] = 0               # garante estado fundamental
        ground, info = select_ground_state(raw, states, ground_state=0)
        samples.append(ground)
        series.append(ar1_series(center))
        trail.record("windows", f"window z={center:.2f} nm", None, info)

    edges = np.arange(-0.3, 4.81, 0.05)
    p5 = gates.p5_overlap(samples, edges, overlap_min=0.10)
    print(f"[P5] {p5.verdict.upper()}: {p5.message}")
    gate_results.append(p5)
    trail.record("analyze", "gate P5", p5.verdict, p5.to_dict())

    if not p5.ok:
        return 2

    # --- WHAM + bootstrap -----------------------------------------------------
    wham = wham_bootstrap(samples, CENTERS, K_FORCE, T_K, n_bootstrap=10,
                          seed=1, zero_z_gt_nm=3.5, bin_width_nm=0.005)
    z, pmf = wham["z_nm"], wham["pmf_kj_mol"]
    mask = (z >= 0.1) & (z <= 4.4)
    truth = true_pmf(z)
    truth = truth - truth[z > 3.5].mean()
    rms = float(np.sqrt(np.mean((pmf[mask] - truth[mask]) ** 2)))
    print(f"WHAM: RMS vs PMF sintetico = {rms:.3f} kJ/mol "
          f"(bootstrap sd medio = {wham['pmf_std_kj_mol'][mask].mean():.3f})")

    # --- difusividade + ISD ---------------------------------------------------
    diff = diffusion_profile(series, CENTERS, dt_ps=1.0, discard_samples=2000)
    isd = integrate_isd(z, pmf, diff["z_nm"], diff["d_primary_cm2_s"],
                        temperature_k=T_K, interval_nm=(0.05, 4.45))
    analytic = integrate_isd(z, truth, z, true_diffusion(z),
                             temperature_k=T_K, interval_nm=(0.05, 4.45))
    print(f"P_eff sintetico recuperado = {isd['peff_cm_s']:.4e} cm/s; "
          f"analitico = {analytic['peff_cm_s']:.4e} cm/s; "
          f"razao = {isd['peff_cm_s'] / analytic['peff_cm_s']:.2f}")
    print(f"Decomposicao: A_F={isd['decomposition']['A_F']:.2f} "
          f"A_D={isd['decomposition']['A_D']:.2f} "
          f"Gamma={isd['decomposition']['Gamma']:.3f}")

    ess = [gates.ess_from_series(s[2000:]) for s in series]
    half_a = wham_solve([s[: len(s) // 2] for s in samples], CENTERS, K_FORCE, T_K,
                  zero_z_gt_nm=3.5, bin_width_nm=0.005)
    half_b = wham_solve([s[len(s) // 2:] for s in samples], CENTERS, K_FORCE, T_K,
                  zero_z_gt_nm=3.5, bin_width_nm=0.005)
    half_rms = float(np.sqrt(np.mean(
        (np.interp(z, half_a["z_nm"], half_a["pmf_kj_mol"])[mask]
         - np.interp(z, half_b["z_nm"], half_b["pmf_kj_mol"])[mask]) ** 2)))
    replica_rmsd = gates.replica_rmsd(
        [(z, prof) for prof in wham["bootstrap_profiles_kj_mol"]])["mean"]
    p6 = gates.p6_convergence(half_rms_kj_mol=half_rms, ess_per_window=ess,
                              replica_rmsd_mean=replica_rmsd)
    print(f"[P6] {p6.verdict.upper()}: {p6.message} "
          f"(metades RMS={half_rms:.3f}, ESS min={min(ess):.0f}, "
          f"RMSD bootstrap={replica_rmsd:.3f} kJ/mol)")
    gate_results.append(p6)
    trail.record("analyze", "gate P6", p6.verdict, p6.to_dict())
    p7 = gates.not_executed("P7", "exemplo sintetico sem itens de execucao")
    gate_results.append(p7)
    trail.record("analyze", "gate P7", p7.verdict, p7.to_dict())

    results = {"gates": [r.to_dict() for r in gate_results], "isd": isd,
               "identity_verified": gate_results[0].details.get("identity_verified", True),
               "headline_peff_allowed": p6.details["headline_peff_allowed"],
               "predictions_vs_obtained": [
                   f"PMF RMS {rms:.3f} kJ/mol (predito < 1.0)",
                   f"P_eff razao {isd['peff_cm_s'] / analytic['peff_cm_s']:.2f} "
                   "(predito dentro de fator 1.5)"]}
    (out / "report.json").write_text(json.dumps(results, indent=2, default=str),
                                     encoding="utf-8")
    (out / "report.md").write_text(render_report(results), encoding="utf-8")
    trail.write_manifest([out / "config.yaml", out / "report.md", out / "report.json"])
    print(f"Relatorio e trilha em {out}/")
    ok = p6.ok and rms < 1.0 and 1 / 1.5 < isd["peff_cm_s"] / analytic["peff_cm_s"] < 1.5
    print("SYNTHETIC_EXAMPLE=" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "runs/synthetic-example"))

"""Integracao ISD e decomposicao da resistencia (M9).

Logica reaproveitada de scripts/analysis/30_calculate_peff.py do pacote
publico (Zenodo v2.0.1), com interface nova: resistencia da meia-bicamada
integrada no intervalo declarado e fator de simetria 2 aplicado exatamente
uma vez, em um unico ponto do codigo, com teste que falha se duplicar.

Decomposicao exata (substituicoes controladas): com X = exp(beta F),
Y = 1/D e media espacial uniforme no intervalo,
  R_meia = (L / D_ref) * A_F * A_D * Gamma,
  A_F   = <X>                       (heterogeneidade do PMF vs. bulk F=0)
  A_D   = D_ref * <Y>               (heterogeneidade de D vs. D_ref do bulk)
  Gamma = <X Y> / (<X> <Y>)         (acoplamento espacial residual)
D_ref e D no maior z do intervalo (lado aquoso), declarado no resultado.
"""

from __future__ import annotations

import numpy as np

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

R_KJ_MOL_K = 0.008314462618
NM_TO_CM = 1.0e-7


def _interp_checked(z, values, grid, name):
    order = np.argsort(z)
    z, values = np.asarray(z, float)[order], np.asarray(values, float)[order]
    if np.any(np.diff(z) <= 0):
        raise ValueError(f"Coordenada nao estritamente crescente em {name}")
    return np.interp(grid, z, values)


def integrate_isd(z_pmf_nm, pmf_kj_mol, z_diff_nm, diffusion_cm2_s,
                  temperature_k: float = 310.15,
                  interval_nm: tuple[float, float] | None = None,
                  half_bilayer: bool = True,
                  core_z_max_nm: float = 0.5,
                  grid_points: int = 2001, convention: str = "standard") -> dict:
    if convention not in ("standard", "archive"):
        raise ValueError("Unknown ISD convention")
    archive = convention == "archive"
    if archive:
        grid_points = 1001
    if temperature_k <= 0 or not np.isfinite(temperature_k) or grid_points < 2:
        raise ValueError("Invalid temperature or grid")
    if any(not np.isfinite(v).all() for v in (z_pmf_nm,pmf_kj_mol,z_diff_nm,diffusion_cm2_s)):
        raise ValueError("Nonfinite input")
    beta = 1.0 / ((0.008314462 if archive else R_KJ_MOL_K) * temperature_k)
    data_lo = max(float(np.min(z_pmf_nm)), float(np.min(z_diff_nm)))
    data_hi = min(float(np.max(z_pmf_nm)), float(np.max(z_diff_nm)))
    if interval_nm is not None:
        lo, hi = float(interval_nm[0]), float(interval_nm[1])
        if lo < data_lo or hi > data_hi:
            raise ValueError(
                f"Intervalo de integracao [{lo:g}, {hi:g}] nm fora dos dados "
                f"(sobreposicao PMF x difusividade: [{data_lo:g}, {data_hi:g}] nm). "
                "Intervalo nao e clipado em silencio: ajuste integration_nm "
                "para dentro dos perfis ou forneca perfis que cubram o intervalo.")
    else:
        lo, hi = data_lo, data_hi
    if hi <= lo:
        raise ValueError("Intervalo de integracao vazio ou perfis sem sobreposicao")
    grid = np.linspace(lo, hi, grid_points)
    free = _interp_checked(z_pmf_nm, pmf_kj_mol, grid, "PMF")
    diff = _interp_checked(z_diff_nm, diffusion_cm2_s, grid, "difusividade")
    if np.any(diff <= 0) or not np.all(np.isfinite(diff)):
        raise ValueError("Difusividade nao positiva ou nao finita no intervalo")
    integrand = np.exp(beta * free) / diff                    # s/cm^2
    resistance_half = float(_trapz(integrand, grid * NM_TO_CM))
    symmetry_factor = 2.0 if half_bilayer else 1.0
    # Trava do fator 2: unica multiplicacao do fator de simetria no codigo.
    resistance_total = symmetry_factor * resistance_half
    core_mask = grid <= core_z_max_nm
    core_fraction = (float(_trapz(integrand[core_mask],
                                        grid[core_mask] * NM_TO_CM))
                     / resistance_half) if core_mask.sum() > 1 else 0.0
    x = np.exp(beta * free)
    y = 1.0 / diff
    d_ref = float(diff[-1])
    if archive:
        bulk = grid >= 3.5
        if bulk.sum() < 2 or not lo < core_z_max_nm < hi:
            raise ValueError("Archive convention requires core and bulk coverage")
        d_ref = float(_trapz(diff[bulk],grid[bulk]) / np.ptp(grid[bulk]))
        # Match the historical resistance audit, including its intermediate PMF grid.
        mid = np.linspace(min(z_pmf_nm), max(z_pmf_nm), 20001)
        fine = np.linspace(lo, hi, 100001)
        energy = np.interp(fine, mid, _interp_checked(z_pmf_nm,pmf_kj_mol,mid,"PMF"))
        density = np.exp(energy/(R_KJ_MOL_K*temperature_k)) / _interp_checked(
            z_diff_nm,diffusion_cm2_s,fine,"D")
        region = np.append(fine[fine < core_z_max_nm], core_z_max_nm)
        core_fraction = float(_trapz(np.interp(region,fine,density),region)/_trapz(density,fine))
    a_f = float(_trapz(x, grid) / (hi - lo))
    a_d = float(d_ref * _trapz(y, grid) / (hi - lo))
    gamma = float((_trapz(x * y, grid) / (hi - lo))
                  / ((_trapz(x, grid) / (hi - lo))
                     * (_trapz(y, grid) / (hi - lo))))
    return {
        "convention": convention, "grid_points": grid_points,
        "interval_nm": [lo, hi],
        "temperature_k": temperature_k,
        "half_bilayer": half_bilayer,
        "symmetry_factor": symmetry_factor,
        "resistance_half_s_per_cm": resistance_half,
        "resistance_total_s_per_cm": resistance_total,
        "peff_cm_s": 1.0 / resistance_total,
        "core_fraction_z_le_0p5nm": core_fraction,
        "core_z_max_nm": core_z_max_nm,
        "decomposition": {"A_F": a_f, "A_D": a_d, "Gamma": gamma,
                          "D_ref_cm2_s": d_ref,
                          "rt_ln_kj_mol": {
                              "A_F": float(np.log(a_f) / beta),
                              "A_D": float(np.log(a_d) / beta),
                              "Gamma": float(np.log(gamma) / beta)}},
    }


def peff_from_profiles(z_pmf_nm, pmf_profiles_kj_mol, z_diff_nm, diffusion_cm2_s,
                       **kwargs) -> dict:
    """Propagacao simples de incerteza: P_eff por perfil (replica/bootstrap)."""
    values = [integrate_isd(z_pmf_nm, p, z_diff_nm, diffusion_cm2_s, **kwargs)["peff_cm_s"]
              for p in pmf_profiles_kj_mol]
    values = np.array(values)
    return {"peff_values_cm_s": values.tolist(),
            "peff_mean_cm_s": float(values.mean()),
            "peff_sd_cm_s": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "peff_median_cm_s": float(np.median(values)),
            "n_profiles": int(len(values))}

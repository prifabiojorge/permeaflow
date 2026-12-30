"""WHAM proprio para janelas harmonicas em z (M7), com bootstrap.

Selecao do estado fundamental da temperagem simulada e etapa explicita
(emenda 2 da R2): WHAM e difusividade operam somente sobre amostras do
estado fundamental declarado; a contagem por janela vai para a trilha.
Binning, tolerancia e criterio de concordancia com `gmx wham` (quando
disponivel) sao parametros declarados (emenda 5 da R2): grade uniforme de
largura `bin_width_nm` (padrao 0,01 nm; bins largos frente ao desvio da
janela enviesam o PMF por discretizacao), iteracao ate variacao maxima das
energias livres de
janela < `tol_kj_mol`, e concordancia esperada RMS <= 0,5 kJ/mol no
intervalo comum (verificacao externa, nao executada sem GROMACS).
"""

from __future__ import annotations

import numpy as np

R_KJ_MOL_K = 0.008314462618


def select_ground_state(samples: np.ndarray, states: np.ndarray,
                        ground_state=0) -> tuple[np.ndarray, dict]:
    """Filtra amostras do estado fundamental; devolve (amostras, contagens).

    Valido para histogramas do WHAM. Para difusividade de Hummer NAO use a
    serie filtrada concatenada (dt nao uniforme nos saltos): use
    diffusion.hummer_diffusion_from_states(), que segmenta trechos contiguos.
    """
    samples = np.asarray(samples, dtype=float)
    states = np.asarray(states)
    if len(samples) != len(states):
        raise ValueError("samples e states com comprimentos diferentes")
    mask = states == ground_state
    info = {"ground_state": ground_state, "n_total": int(len(samples)),
            "n_ground": int(mask.sum()),
            "fraction_ground": float(mask.mean()) if len(samples) else 0.0}
    if info["n_ground"] == 0:
        raise ValueError(f"Nenhuma amostra do estado fundamental {ground_state!r}")
    return samples[mask], info


def wham(samples_per_window: list[np.ndarray], centers_nm: np.ndarray,
         force_constant_kj_mol_nm2: float, temperature_k: float = 310.15,
         bin_width_nm: float = 0.01, tol_kj_mol: float = 1e-7,
         max_iter: int = 100000,
         zero_z_gt_nm: float | None = None) -> dict:
    """Resolve WHAM para vies harmonico U_i(z) = 0,5 k (z - z_i)^2.

    Retorna grade z, F(z) em kJ/mol (zero opcional na media de z > limiar),
    energias livres de janela, iteracoes e residuo final.
    """
    centers = np.asarray(centers_nm, dtype=float)
    k = float(force_constant_kj_mol_nm2)
    beta = 1.0 / (R_KJ_MOL_K * temperature_k)
    all_samples = np.concatenate(samples_per_window)
    lo = min(float(all_samples.min()), float(centers.min())) - bin_width_nm
    hi = max(float(all_samples.max()), float(centers.max())) + bin_width_nm
    edges = np.arange(lo, hi + bin_width_nm, bin_width_nm)
    z = 0.5 * (edges[:-1] + edges[1:])
    counts = np.array([np.histogram(s, bins=edges)[0] for s in samples_per_window],
                      dtype=float)
    n_i = counts.sum(axis=1)
    if np.any(n_i == 0):
        raise ValueError("Janela sem amostras na grade do WHAM")
    bias = 0.5 * k * (z[None, :] - centers[:, None]) ** 2      # (janela, bin)
    exp_neg_beta_bias = np.exp(-beta * bias)
    total_counts = counts.sum(axis=0)

    def _prob(f):
        denom = np.sum(n_i[:, None] * np.exp(beta * (f - f.mean()))[:, None]
                       * exp_neg_beta_bias, axis=0)
        prob = np.where(total_counts > 0,
                        total_counts / np.maximum(denom, 1e-300), 0.0)
        return prob / (prob.sum() * bin_width_nm)

    def _equations(f):
        # Iteracao de ponto fixo do WHAM tem modo lento (inclinacao do PMF)
        # em que o passo fica pequeno longe da solucao; resolver o sistema
        # nao-linear diretamente evita parada prematura.
        f_new = -np.log(exp_neg_beta_bias @ (_prob(f) * bin_width_nm)) / beta
        return (f_new - f_new.mean()) - (f - f.mean())

    from scipy.optimize import root
    sol = root(_equations, np.zeros(len(centers)), method="hybr",
               options={"xtol": tol_kj_mol})
    f = sol.x
    resid = float(np.max(np.abs(_equations(f))))
    iteration = int(sol.nfev)
    if resid > max(tol_kj_mol, 1e-8):
        raise RuntimeError(
            f"WHAM nao convergiu (residuo {resid:g} kJ/mol apos {iteration} avaliacoes)")
    prob = _prob(f)
    with np.errstate(divide="ignore"):
        pmf = np.where(prob > 0, -np.log(prob) / beta, np.nan)
    finite = np.isfinite(pmf)
    pmf = np.interp(z, z[finite], pmf[finite])
    if zero_z_gt_nm is not None:
        bulk = pmf[z > zero_z_gt_nm]
        if len(bulk) < 3:
            raise ValueError("Regiao de referencia do zero do PMF com < 3 pontos")
        pmf = pmf - float(np.mean(bulk))
    return {"z_nm": z, "pmf_kj_mol": pmf, "window_free_energies_kj_mol": f,
            "iterations": iteration, "residual_kj_mol": resid,
            "bin_width_nm": bin_width_nm, "tol_kj_mol": tol_kj_mol}


def wham_bootstrap(samples_per_window: list[np.ndarray], centers_nm: np.ndarray,
                   force_constant_kj_mol_nm2: float, temperature_k: float = 310.15,
                   n_bootstrap: int = 50, seed: int = 0, **wham_kwargs) -> dict:
    """Bootstrap por reamostragem dentro de cada janela (unidade: amostra).

    Declarado: reamostrar amostras individuais subestima a incerteza se a
    serie for correlacionada; o ESS do P6 e o contrapeso registrado.
    """
    rng = np.random.default_rng(seed)
    base = wham(samples_per_window, centers_nm, force_constant_kj_mol_nm2,
                temperature_k, **wham_kwargs)
    profiles = []
    for _ in range(n_bootstrap):
        resampled = [rng.choice(s, size=len(s), replace=True)
                     for s in samples_per_window]
        boot = wham(resampled, centers_nm, force_constant_kj_mol_nm2,
                    temperature_k, **wham_kwargs)
        profiles.append(np.interp(base["z_nm"], boot["z_nm"], boot["pmf_kj_mol"]))
    profiles = np.array(profiles)
    base["pmf_std_kj_mol"] = profiles.std(axis=0, ddof=1)
    base["bootstrap_profiles_kj_mol"] = profiles
    base["n_bootstrap"] = n_bootstrap
    return base

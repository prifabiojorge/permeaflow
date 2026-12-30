"""Difusividade posicional de Hummer (M8): ACF primario e PACF sensibilidade.

D(z) = <dz^2> / tau_corr, com tau_corr da autocorrelacao normalizada da
coordenada restrita. Primario: integracao trapezoidal ate a ultima amostra antes do primeiro
cruzamento negativo, SEM teto de lag por padrao (regra historica
demonstrada byte a byte; um teto de 50 ps alterou a permeabilidade em
+156,84% no caso de referencia). Teto so explicito via
primary_max_lag_ps e registrado no resultado. Sensibilidade: ajuste mono/bi-exponencial
da PACF em 0 < t <= 200 ps, retendo o de maior R2. Os dois estimadores usam
as mesmas trajetorias: comparacao de sensibilidade, nao validacao
independente.

Temperagem simulada: NUNCA filtre a serie ao estado fundamental e concatene
os trechos para a ACF -- os saltos entre trechos nao contiguos quebram o dt
uniforme e enviesam tau_corr. Use hummer_diffusion_from_states(), que
segmenta os trechos contiguos do estado fundamental e combina as ACFs sem
pares que cruzem fronteira de segmento. hummer_diffusion() supoe serie
contigua com dt uniforme.
"""

from __future__ import annotations

import numpy as np

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
from scipy.optimize import curve_fit

NM2_PER_PS_TO_CM2_PER_S = 1.0e-2   # 1 nm^2/ps = 1e-14 cm^2 / 1e-12 s


def normalized_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    fft = np.fft.rfft(x, n=2 * n)
    acov = np.fft.irfft(fft * np.conj(fft))[: max_lag + 1] / n
    if acov[0] == 0:
        raise ValueError("Serie com variancia zero: difusividade indefinida")
    return acov / acov[0]


def _tau_primary(acf: np.ndarray, dt_ps: float) -> float:
    """Integral trapezoidal da ACF ate o 1o cruzamento negativo (interpolado)."""
    below = np.nonzero(acf[1:] <= 0)[0]
    if len(below) == 0:
        end = len(acf) - 1
        return float(_trapz(acf[: end + 1], dx=dt_ps))
    i = int(below[0]) + 1            # primeiro indice com acf <= 0
    frac = acf[i - 1] / (acf[i - 1] - acf[i])
    t_cross = (i - 1 + frac) * dt_ps
    area = _trapz(acf[:i], dx=dt_ps)
    area += 0.5 * acf[i - 1] * (t_cross - (i - 1) * dt_ps)
    return float(area)


def _tau_pacf_fit(acf: np.ndarray, dt_ps: float, fit_ps: float) -> tuple[float, str, float]:
    t = np.arange(len(acf)) * dt_ps
    mask = (t > 0) & (t <= fit_ps)
    tf, yf = t[mask], acf[mask]

    def r2(yhat):
        ss = np.sum((yf - yhat) ** 2)
        tot = np.sum((yf - yf.mean()) ** 2)
        return 1.0 - ss / tot if tot > 0 else 0.0

    candidates = []
    try:
        (tau,), _ = curve_fit(lambda tt, tau: np.exp(-tt / tau), tf, yf,
                              p0=[10.0], bounds=(1e-3, 1e5), maxfev=20000)
        candidates.append((float(tau), "mono", r2(np.exp(-tf / tau))))
    except Exception:
        pass
    try:
        def bi(tt, a, t1, t2):
            return a * np.exp(-tt / t1) + (1 - a) * np.exp(-tt / t2)
        (a, t1, t2), _ = curve_fit(bi, tf, yf, p0=[0.7, 2.0, 30.0],
                                   bounds=([0.0, 1e-3, 1e-3], [1.0, 1e4, 1e5]),
                                   maxfev=20000)
        candidates.append((float(a * t1 + (1 - a) * t2), "bi", r2(bi(tf, a, t1, t2))))
    except Exception:
        pass
    if not candidates:
        raise RuntimeError("Ajuste PACF nao convergiu (mono nem bi-exponencial)")
    return max(candidates, key=lambda c: c[2])


def hummer_diffusion(z_series_nm: np.ndarray, dt_ps: float,
                     discard_samples: int = 0,
                     primary_max_lag_ps: float | None = None,
                     sensitivity_max_lag_ps: float = 500.0,
                     sensitivity_fit_ps: float = 200.0) -> dict:
    """D primario e de sensibilidade para uma janela, em cm^2/s."""
    x = np.asarray(z_series_nm, dtype=float)[discard_samples:]
    if len(x) < 100:
        raise ValueError("Serie curta demais apos o descarte para difusividade")
    var = float(np.var(x))
    lag_primary = (len(x) - 1 if primary_max_lag_ps is None
                   else min(int(primary_max_lag_ps / dt_ps), len(x) - 1))
    tau_primary = _tau_primary(normalized_acf(x, lag_primary), dt_ps)
    lag_sens = min(int(sensitivity_max_lag_ps / dt_ps), len(x) - 1)
    tau_sens, model, fit_r2 = _tau_pacf_fit(
        normalized_acf(x, lag_sens), dt_ps, sensitivity_fit_ps)
    return {
        "variance_nm2": var,
        "tau_primary_ps": tau_primary,
        "tau_sensitivity_ps": tau_sens,
        "sensitivity_model": model,
        "sensitivity_r2": fit_r2,
        "d_primary_cm2_s": var / tau_primary * NM2_PER_PS_TO_CM2_PER_S,
        "d_sensitivity_cm2_s": var / tau_sens * NM2_PER_PS_TO_CM2_PER_S,
        "n_samples_used": int(len(x)),
        "primary_max_lag_ps": primary_max_lag_ps,
    }


def diffusion_profile(series_per_window: list[np.ndarray], centers_nm: np.ndarray,
                      dt_ps: float, **kwargs) -> dict:
    rows = [hummer_diffusion(s, dt_ps, **kwargs) for s in series_per_window]
    return {
        "z_nm": np.asarray(centers_nm, dtype=float),
        "d_primary_cm2_s": np.array([r["d_primary_cm2_s"] for r in rows]),
        "d_sensitivity_cm2_s": np.array([r["d_sensitivity_cm2_s"] for r in rows]),
        "per_window": rows,
    }


# ------------------------------------------------- temperagem: segmentacao

def ground_state_segments(z_series_nm: np.ndarray, states: np.ndarray,
                          ground_state=0) -> tuple[list[np.ndarray], dict]:
    """Trechos contiguos do estado fundamental, sem concatenar saltos."""
    z = np.asarray(z_series_nm, dtype=float)
    states = np.asarray(states)
    if len(z) != len(states):
        raise ValueError("z_series_nm e states com comprimentos diferentes")
    segments: list[np.ndarray] = []
    start = None
    for i, s in enumerate(states):
        if s == ground_state and start is None:
            start = i
        elif s != ground_state and start is not None:
            segments.append(z[start:i])
            start = None
    if start is not None:
        segments.append(z[start:])
    info = {"ground_state": ground_state, "n_total": int(len(z)),
            "n_ground": int(sum(len(s) for s in segments)),
            "n_segments": len(segments),
            "segment_lengths": [int(len(s)) for s in segments]}
    if info["n_ground"] == 0:
        raise ValueError(f"Nenhuma amostra do estado fundamental {ground_state!r}")
    return segments, info


def _pooled_acf(segments: list[np.ndarray], max_lag: int) -> tuple[np.ndarray, float]:
    """ACF normalizada combinada: pares so dentro de cada segmento.

    Numerador e denominador ponderados pelo numero de pares em cada lag;
    variancia combinada em torno da media de cada segmento (sem salto entre
    trechos). Devolve (acf_normalizada, variancia_combinada_nm2).
    """
    num = np.zeros(max_lag + 1)
    pairs = np.zeros(max_lag + 1)
    var_num = 0.0
    var_den = 0
    for seg in segments:
        x = np.asarray(seg, dtype=float)
        if len(x) < 2:
            continue
        x = x - x.mean()
        var_num += float(np.dot(x, x))
        var_den += len(x)
        lag = min(max_lag, len(x) - 1)
        fft = np.fft.rfft(x, n=2 * len(x))
        acov_sum = np.fft.irfft(fft * np.conj(fft))[: lag + 1]
        num[: lag + 1] += acov_sum
        pairs[: lag + 1] += len(x) - np.arange(lag + 1)
    if var_den == 0 or pairs[0] == 0:
        raise ValueError("Segmentos curtos demais para difusividade")
    variance = var_num / var_den
    if variance == 0:
        raise ValueError("Serie com variancia zero: difusividade indefinida")
    acov = np.where(pairs > 0, num / np.maximum(pairs, 1), 0.0)
    return acov / variance, float(variance)


def hummer_diffusion_from_states(z_series_nm: np.ndarray, states: np.ndarray,
                                 dt_ps: float, ground_state=0,
                                 discard_samples: int = 0,
                                 primary_max_lag_ps: float | None = None,
                                 sensitivity_max_lag_ps: float = 500.0,
                                 sensitivity_fit_ps: float = 200.0) -> dict:
    """D de Hummer sobre trechos contiguos do estado fundamental.

    discard_samples descarta o inicio da serie original (antes de segmentar).
    Segmentos com menos de 2 amostras nao contribuem pares; a contagem de
    segmentos e comprimentos vai no resultado para a trilha.
    """
    z = np.asarray(z_series_nm, dtype=float)[discard_samples:]
    st = np.asarray(states)[discard_samples:]
    segments, info = ground_state_segments(z, st, ground_state)
    usable = [s for s in segments if len(s) >= 2]
    if sum(len(s) for s in usable) < 100:
        raise ValueError(
            "Amostras do estado fundamental insuficientes apos segmentacao "
            f"({info['n_ground']} em {info['n_segments']} segmento(s)); "
            "difusividade nao estimada sobre trechos concatenados.")
    lag_primary = (max(len(s) for s in usable) - 1 if primary_max_lag_ps is None
                   else int(primary_max_lag_ps / dt_ps))
    acf_p, var = _pooled_acf(usable, lag_primary)
    tau_primary = _tau_primary(acf_p, dt_ps)
    lag_sens = int(sensitivity_max_lag_ps / dt_ps)
    acf_s, _ = _pooled_acf(usable, lag_sens)
    tau_sens, model, fit_r2 = _tau_pacf_fit(acf_s, dt_ps, sensitivity_fit_ps)
    return {
        "variance_nm2": var,
        "tau_primary_ps": tau_primary,
        "tau_sensitivity_ps": tau_sens,
        "sensitivity_model": model,
        "sensitivity_r2": fit_r2,
        "d_primary_cm2_s": var / tau_primary * NM2_PER_PS_TO_CM2_PER_S,
        "d_sensitivity_cm2_s": var / tau_sens * NM2_PER_PS_TO_CM2_PER_S,
        "n_samples_used": info["n_ground"],
        "primary_max_lag_ps": primary_max_lag_ps,
        "segmentation": info,
    }

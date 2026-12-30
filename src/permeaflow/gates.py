"""Portoes de auditoria P1-P7 como codigo (R2, com emendas pos-parecer).

Comportamento comum: reprovacao para o fluxo com mensagem acionavel que diz
o que foi medido, qual era o criterio e o que fazer. Nenhum portao corrige
entrada por conta propria nem afrouxa criterio depois de ver o resultado.
Pular um portao exige justificativa registrada (ver P3); o registro vai para
a trilha de auditoria.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PASS, WARN, FAIL, INCONCLUSIVE = "pass", "warn", "fail", "inconclusive"
NOT_EXECUTED = "not_executed"


@dataclass
class GateResult:
    gate: str
    verdict: str
    message: str
    details: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict in (PASS, WARN)

    def to_dict(self) -> dict:
        return {"gate": self.gate, "verdict": self.verdict,
                "message": self.message, "details": self.details}


class GateFailure(RuntimeError):
    """Reprovacao de portao que para o fluxo."""

    def __init__(self, result: GateResult):
        self.result = result
        super().__init__(f"[{result.gate}] {result.message}")


def not_executed(gate: str, reason: str) -> GateResult:
    """Portao nao executado: registrado como ausente, nunca como aprovado."""
    return GateResult(gate, NOT_EXECUTED,
                      f"Nao executado: {reason}. Ausencia registrada na trilha e "
                      "no relatorio; nao conta como aprovacao.",
                      {"executed": False})


def require(result: GateResult) -> GateResult:
    if result.verdict == FAIL:
        raise GateFailure(result)
    return result


# ---------------------------------------------------------------- P1 identidade

def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        return Chem, rdMolDescriptors
    except ImportError:
        return None, None


def _inchi_key_and_inchi(smiles: str):
    Chem, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES nao interpretavel pelo RDKit: {smiles!r}")
    return Chem.MolToInchiKey(mol), Chem.MolToInchi(mol)


def _structure_smiles_from_file(path: str | Path) -> str:
    Chem, _ = _rdkit()
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".sdf":
        suppl = Chem.SDMolSupplier(str(p), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(p), removeHs=False)
    elif suffix == ".gro":
        raise ValueError(
            "GRO nao e fonte de identidade (sem ligacoes); forneca SDF ou mol2.")
    else:
        raise ValueError(f"Formato de estrutura nao suportado para P1: {suffix}")
    if mol is None:
        raise ValueError(f"RDKit nao leu estrutura de {p}")
    return Chem.MolToSmiles(mol)


def _undefined_stereo_centers(smiles: str) -> list:
    """Centros estereogenicos potenciais sem atribuicao (RDKit)."""
    Chem, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    return [int(i) for i, label in centers if label == "?"]


def p1_identity(smiles_declared: str | None,
                structure_smiles: str | None = None,
                structure_path: str | Path | None = None,
                mode: str = "production") -> GateResult:
    """P1: SMILES declarado obrigatorio; ida e volta por InChIKey com RDKit.

    Sem RDKit: producao reprova e o relatorio e marcado
    "identidade nao verificada"; analise de perfis existentes segue com aviso.
    InChIKey com estereoquimica indefinida x definida reprova (formato).
    """
    if not smiles_declared:
        return GateResult("P1", FAIL,
            "SMILES declarado ausente na configuracao. Declare compound.smiles_declared "
            "(com estereoquimica) antes de qualquer producao; nome sistematico sozinho "
            "nao e verificavel computacionalmente nesta versao.")
    Chem, _ = _rdkit()
    if Chem is None:
        msg = ("identidade nao verificada: RDKit ausente, ida e volta nome-estrutura "
               "nao executada. Instale o extra [identity] (pip install 'permeaflow[identity]') "
               "para produzir; analise de perfis existentes pode seguir com esta marca.")
        verdict = FAIL if mode == "production" else WARN
        return GateResult("P1", verdict, msg,
                          {"identity_verified": False, "smiles_declared": smiles_declared})
    try:
        key_decl, inchi_decl = _inchi_key_and_inchi(smiles_declared)
        # structure_path (arquivo real da simulacao) tem precedencia sobre
        # structure_smiles digitado, que nao prova vinculo com a topologia.
        other = None
        if structure_path is not None:
            other = _structure_smiles_from_file(structure_path)
        elif structure_smiles is not None:
            other = structure_smiles
        if other is None:
            return GateResult("P1", FAIL,
                "Nenhuma estrutura de simulacao fornecida para confrontar com o SMILES "
                "declarado. Forneca structure_smiles ou structure_path (SDF/mol2).")
        key_struct, inchi_struct = _inchi_key_and_inchi(other)
    except ValueError as exc:
        return GateResult("P1", FAIL, f"P1 nao executavel: {exc}")
    details = {"identity_verified": False, "inchikey_declared": key_decl,
               "inchikey_structure": key_struct}
    stereo_decl = "/t" in inchi_decl
    stereo_struct = "/t" in inchi_struct
    if stereo_decl != stereo_struct:
        return GateResult("P1", FAIL,
            "Estereoquimica indefinida em uma das vias e definida na outra "
            f"(declarado: {key_decl}; estrutura: {key_struct}). Corrija o arquivo de "
            "estrutura para declarar a estereoquimica (paridade no SDF / SMILES "
            "isomerico); identidade ambigua nao produz.", details)
    if key_decl == key_struct:
        undefined = (_undefined_stereo_centers(smiles_declared)
                     or _undefined_stereo_centers(other))
        if undefined:
            details["identity_verified"] = False
            details["undefined_stereo_centers"] = undefined
            msg = ("Estereoquimica indefinida dos dois lados: ha centro(s) "
                   "estereogenico(s) potencial(is) sem definicao no SMILES "
                   "declarado e na estrutura, e InChIKeys iguais nao provam o "
                   "isomero simulado. Declare a estereoquimica (SMILES "
                   "isomerico / paridade no SDF); identidade ambigua nao produz.")
            return GateResult("P1", FAIL if mode == "production" else WARN,
                              msg, details)
    if key_decl != key_struct:
        return GateResult("P1", FAIL,
            f"InChIKey divergente: declarado {key_decl} x estrutura {key_struct}. "
            "Confira se o arquivo de estrutura e o composto declarado (conectividade, "
            "estereoquimica, carga); nenhum calculo comeca com identidade divergente.",
            details)
    details["identity_verified"] = True
    return GateResult("P1", PASS,
                      f"Identidade conferida por InChIKey ({key_decl}).", details)


# ---------------------------------------------------------------- P2 microestado

def p2_microstate(fraction_dominant: float, formal_charge: float,
                  topology_charge_sum: float,
                  multiple_microstates_decision: bool = False,
                  predictor_declared: str | None = None,
                  fraction_min: float = 0.90,
                  charge_tol: float = 0.01) -> GateResult:
    """P2: decisao registrada de microestado (v1 nao mede pKa)."""
    details = {"fraction_dominant": fraction_dominant,
               "formal_charge": formal_charge,
               "topology_charge_sum": topology_charge_sum,
               "predictor_declared": predictor_declared}
    if not np.isfinite([formal_charge, topology_charge_sum]).all():
        return GateResult("P2", FAIL, "Nonfinite charge.")
    if not (0.0 <= fraction_dominant <= 1.0):
        return GateResult("P2", FAIL,
            f"Fracao do microestado dominante fora de [0, 1]: "
            f"{fraction_dominant!r}. Corrija o valor declarado (fracao, nao "
            "percentual nem contagem) antes de qualquer producao.", details)
    if abs(topology_charge_sum - formal_charge) > charge_tol:
        return GateResult("P2", FAIL,
            f"Carga da topologia ({topology_charge_sum:+.3f} e) diverge da carga formal "
            f"do microestado eleito ({formal_charge:+.3f} e) alem de {charge_tol} e. "
            "Corrija a topologia ou o microestado declarado; nao simule com carga errada.",
            details)
    if fraction_dominant < fraction_min and not multiple_microstates_decision:
        return GateResult("P2", FAIL,
            f"Fracao do microestado dominante = {fraction_dominant:.2f} < {fraction_min:.2f} "
            "no pH alvo e nao ha decisao registrada de simular multiplos microestados. "
            "Registre a decisao (qual microestado, ou ambos) na configuracao; o pipeline "
            "nao elege pelo usuario.", details)
    if not predictor_declared:
        return GateResult("P2", WARN,
            "Microestado aceito, mas nenhum preditor de pKa externo foi declarado. "
            "Declare o metodo/fonte da fracao estimada para a trilha.", details)
    return GateResult("P2", PASS,
                      "Microestado e carga conferidos com decisao registrada.", details)


# ---------------------------------------------------------------- P3 CGenFF

_PENALTY_RE = re.compile(r"penalty\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def parse_cgenff_penalties(path: str | Path) -> list[tuple[str, float]]:
    """Le penalidades de um relatorio CGenFF (.prm/.str): linhas 'penalty= X'."""
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _PENALTY_RE.search(line)
        if m:
            term = line.split("!")[0].strip()[:80]
            out.append((term, float(m.group(1))))
    return out


def p3_penalties(penalties: list[tuple[str, float]],
                 justification: str | None = None,
                 missing_terms: list[str] | None = None,
                 warn_above: float = 10.0, fail_above: float = 50.0) -> GateResult:
    """P3: <10 ok; 10-50 destaque; >50 reprova sem justificativa registrada."""
    if missing_terms:
        return GateResult("P3", FAIL,
            f"Termos sem parametro CGenFF: {missing_terms}. Parametrizacao incompleta "
            "nao produz; complete ou substitua os termos antes da montagem.",
            {"missing_terms": missing_terms})
    if not penalties:
        return GateResult("P3", FAIL,
            "Nenhuma penalidade CGenFF lida. Forneca o relatorio de penalidades "
            "(.prm/.str) para auditar a parametrizacao.")
    if not np.isfinite([v for _, v in penalties] + [warn_above, fail_above]).all() or not 0 <= warn_above <= fail_above:
        return GateResult("P3", FAIL, "Invalid penalties or thresholds.")
    worst = sorted(penalties, key=lambda t: t[1], reverse=True)
    above_fail = [(t, v) for t, v in worst if v > fail_above]
    above_warn = [(t, v) for t, v in worst if warn_above <= v <= fail_above]
    details = {"n_terms": len(penalties), "max_penalty": worst[0][1],
               "above_fail": above_fail[:20], "above_warn_count": len(above_warn),
               "justification": justification}
    if above_fail and not (justification and justification.strip()):
        listing = "; ".join(f"{t} (penalty={v:g})" for t, v in above_fail[:10])
        return GateResult("P3", FAIL,
            f"{len(above_fail)} termo(s) com penalidade CGenFF > {fail_above:g} sem "
            f"justificativa registrada: {listing}. Reotimize/valide contra QM ou registre "
            "a aceitacao declarada como limitacao (cgenff.justification) antes da "
            "producao.", details)
    if above_fail or above_warn:
        return GateResult("P3", WARN,
            f"Penalidades CGenFF com destaque: max={worst[0][1]:g}, "
            f"{len(above_fail)} acima de {fail_above:g} (justificativa registrada), "
            f"{len(above_warn)} entre {warn_above:g} e {fail_above:g}. Destaque vai ao "
            "relatorio.", details)
    return GateResult("P3", PASS,
                      f"Todas as {len(penalties)} penalidades CGenFF < {warn_above:g}.",
                      details)


# ---------------------------------------------------------------- P4 sistema

def p4_system(expected_counts: dict, actual_counts: dict,
              net_charge: float, expected_net_charge: float = 0.0,
              charge_tol: float = 0.01) -> GateResult:
    """P4: contagens exatas por especie e neutralidade declarada."""
    diffs = {}
    for species in sorted(set(expected_counts) | set(actual_counts)):
        exp, act = expected_counts.get(species), actual_counts.get(species)
        if exp != act:
            diffs[species] = {"expected": exp, "actual": act}
    details = {"count_diffs": diffs, "net_charge": net_charge}
    if diffs:
        return GateResult("P4", FAIL,
            f"Contagens do sistema divergem do declarado: {diffs}. Corrija a montagem "
            "ou a declaracao; o numero que vai para o texto nasce aqui.", details)
    if not np.isfinite(net_charge) or abs(net_charge - expected_net_charge) > charge_tol:
        return GateResult("P4", FAIL,
            f"Carga liquida do sistema = {net_charge:+.3f} e, esperado "
            f"{expected_net_charge:+.3f} e. Ajuste ions/protonacao antes de gerar janelas.",
            details)
    return GateResult("P4", PASS, "Contagens exatas e neutralidade conferidas.", details)


# ---------------------------------------------------------------- P5 sobreposicao

def overlap_coefficient(samples_a: np.ndarray, samples_b: np.ndarray,
                        bin_edges: np.ndarray) -> float:
    """Coeficiente de sobreposicao entre histogramas normalizados.

    O(a,b) = integral min(p_a(z), p_b(z)) dz, com p histogramas normalizados
    (densidade) na mesma grade. Vale 1 para distribuicoes identicas e 0 para
    suportes disjuntos. Formula fixada na R3 (emenda 4 da R2).
    """
    pa, _ = np.histogram(samples_a, bins=bin_edges, density=True)
    pb, _ = np.histogram(samples_b, bins=bin_edges, density=True)
    widths = np.diff(bin_edges)
    return float(np.sum(np.minimum(pa, pb) * widths))


def p5_overlap(samples_per_window: list[np.ndarray], bin_edges: np.ndarray,
               overlap_min: float = 0.10) -> GateResult:
    """P5: sobreposicao >= limiar entre cada par de janelas vizinhas."""
    if len(samples_per_window) < 2:
        return GateResult("P5", FAIL, "Menos de duas janelas: sobreposicao indefinida.")
    edges = np.asarray(bin_edges, float)
    if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or not 0 <= overlap_min <= 1):
        return GateResult("P5", FAIL, "Invalid histogram grid or threshold.")
    for i, window in enumerate(samples_per_window):
        w = np.asarray(window, float)
        if (w.ndim != 1 or not w.size or not np.isfinite(w).all()
                or w.min() < edges[0] or w.max() > edges[-1]):
            return GateResult("P5", FAIL, f"Window {i} empty, invalid or outside bins.")
    overlaps = [overlap_coefficient(samples_per_window[i], samples_per_window[i + 1],
                                    bin_edges)
                for i in range(len(samples_per_window) - 1)]
    if not np.isfinite(overlaps).all():
        return GateResult("P5", FAIL, "Undefined overlap.")
    bad = [(i, i + 1, round(o, 4)) for i, o in enumerate(overlaps) if o < overlap_min]
    details = {"overlaps": [round(o, 4) for o in overlaps], "overlap_min": overlap_min}
    if bad:
        return GateResult("P5", FAIL,
            f"Sobreposicao abaixo de {overlap_min} entre janelas vizinhas {bad}. "
            "Nao gerar PMF sobre regiao sem amostragem: insira janela intermediaria, "
            "reduza a constante harmonica ou estenda o tempo (escolha registrada).",
            details)
    return GateResult("P5", PASS,
                      f"Sobreposicao minima entre vizinhas = {min(overlaps):.3f} "
                      f">= {overlap_min}.", details)


# ---------------------------------------------------------------- P6 convergencia

def ess_from_series(x: np.ndarray) -> float:
    """Tamanho efetivo de amostra: ESS = N / tau_int,
    tau_int = 1 + 2 * soma_{t>=1} rho(t), somando ate o primeiro rho <= 0.
    Formula fixada na R3 (emenda 4 da R2)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4:
        return float(n)
    x = x - x.mean()
    var = float(np.dot(x, x) / n)
    if var == 0:
        return float(n)
    fft = np.fft.rfft(x, n=2 * n)
    acov = np.fft.irfft(fft * np.conj(fft))[:n] / n
    rho = acov / var
    tau = 1.0
    for r in rho[1:]:
        if r <= 0:
            break
        tau += 2.0 * float(r)
    return float(n / max(tau, 1.0))


def replica_rmsd(profiles: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """RMSD par a par entre perfis F(z) ja referenciados ao mesmo zero."""
    if len(profiles) < 2:
        return {"pairwise": [], "mean": float("nan"), "sd": float("nan")}
    lo = max(float(z.min()) for z, _ in profiles)
    hi = min(float(z.max()) for z, _ in profiles)
    grid = np.linspace(lo, hi, 501)
    vals = [np.interp(grid, z, f) for z, f in profiles]
    pairwise = []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            pairwise.append(float(np.sqrt(np.mean((vals[i] - vals[j]) ** 2))))
    return {"pairwise": pairwise, "mean": float(np.mean(pairwise)),
            "sd": float(np.std(pairwise, ddof=1)) if len(pairwise) > 1 else 0.0}


def p6_convergence(half_rms_kj_mol: float | None = None,
                   ess_per_window: list[float] | None = None,
                   replica_rmsd_mean: float | None = None,
                   half_rms_max: float = 1.0, ess_min: float = 50.0,
                   replica_rmsd_max: float = 2.0, expected_windows: int | None = None) -> GateResult:
    """P6: criterios pre-registrados; falha = inconclusivo, sem P_eff de manchete.

    Limiares calibrados no caso publicado (RMSD entre replicas 1,34+-0,07
    kJ/mol); sao padroes declarados, configuraveis antes da producao.
    """
    values = [half_rms_max, ess_min, replica_rmsd_max]
    values.extend(v for v in (half_rms_kj_mol, replica_rmsd_mean) if v is not None)
    if ess_per_window is not None:
        ess_per_window = list(ess_per_window)
        values.extend(ess_per_window)
    if (not np.isfinite(values).all() or min(values) < 0
            or (ess_per_window and min(ess_per_window) <= 0)
            or (expected_windows is not None and len(ess_per_window or []) != expected_windows)):
        return GateResult("P6", INCONCLUSIVE, "Invalid metrics or incomplete ESS coverage.",
                          {"headline_peff_allowed": False, "expected_windows": expected_windows})
    failures = []
    missing = []
    if half_rms_kj_mol is None:
        missing.append("metades temporais (half_rms_kj_mol)")
    if not ess_per_window:
        missing.append("ESS por janela (ess_per_window)")
    if replica_rmsd_mean is None:
        missing.append("RMSD entre replicas (replica_rmsd_mean)")
    details = {"half_rms_kj_mol": half_rms_kj_mol,
               "replica_rmsd_mean": replica_rmsd_mean,
               "ess_min_observed": min(ess_per_window) if ess_per_window else None,
               "thresholds": {"half_rms_max": half_rms_max, "ess_min": ess_min,
                              "replica_rmsd_max": replica_rmsd_max}}
    if half_rms_kj_mol is not None and half_rms_kj_mol > half_rms_max:
        failures.append(f"metades temporais RMS={half_rms_kj_mol:.3f} > {half_rms_max} kJ/mol")
    if ess_per_window:
        weak = [i for i, e in enumerate(ess_per_window) if e < ess_min]
        if weak:
            failures.append(f"ESS < {ess_min:g} nas janelas {weak}")
            details["weak_windows"] = weak
    if replica_rmsd_mean is not None and replica_rmsd_mean > replica_rmsd_max:
        failures.append(f"RMSD entre replicas={replica_rmsd_mean:.3f} > {replica_rmsd_max} kJ/mol")
    details["missing_criteria"] = missing
    details["headline_peff_allowed"] = not failures and not missing
    if missing and not failures:
        return GateResult("P6", INCONCLUSIVE,
            "Convergencia nao demonstrada: criterio(s) pre-registrado(s) "
            "ausente(s): " + "; ".join(missing)
            + ". Portao sem dados nao aprova; veredito inconclusivo, sem "
              "P_eff de manchete. Forneca os criterios na secao convergence "
              "da configuracao.", details)
    if failures:
        return GateResult("P6", INCONCLUSIVE,
            "Convergencia nao demonstrada pelos criterios pre-registrados: "
            + "; ".join(failures)
            + (("; criterio(s) ausente(s): " + "; ".join(missing)) if missing else "")
            + ". Veredito inconclusivo: estenda conforme a regra registrada ou declare "
              "o resultado nao convergido, sem P_eff de manchete.", details)
    return GateResult("P6", PASS,
                      "Criterios de convergencia pre-registrados cumpridos.", details)

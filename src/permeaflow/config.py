"""Configuracao YAML por execucao, com padroes declarados."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULTS = {
    "run": {"name": "permeaflow-run", "mode": "analysis"},
    "compound": {"smiles_declared": None, "systematic_name": None, "ph": 7.4},
    "protocol": {"temperature_k": 310.15, "replicas": 3, "ns_per_window": 20,
                 "force_constant_kj_mol_nm2": 1000.0},
    # diffusion_unit None: detectar do cabecalho do arquivo, senao interromper.
    "analysis": {"pmf_zero_z_gt_nm": 3.5, "bootstrap_n": 50,
                 "diffusion_unit": None, "half_bilayer": True},
    "gates": {"cgenff_penalty_warn": 10.0, "cgenff_penalty_fail": 50.0,
              "overlap_min": 0.10, "replica_rmsd_max_kj_mol": 2.0,
              "ess_min_per_window": 50.0, "half_rms_max_kj_mol": 1.0,
              "max_extension_rounds": 2},
}


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    config = _merge(DEFAULTS, raw)
    config["_config_path"] = str(path)
    return config

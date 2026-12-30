"""Estado de execucao e retomada idempotente (P7).

Item concluido nunca e reexecutado nem sobrescrito. Completude exige hash
da saida E contagem de quadros/tempo esperado conferidos (emenda 8 da R2):
trajetoria truncada tem hash valido de si mesma e reprova pela contagem.
Divergencia aborta a retomada sem apagar nada.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StateDivergence(RuntimeError):
    pass


class RunState:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"items": {}}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True),
                       encoding="utf-8")
        tmp.replace(self.path)

    def register(self, item_id: str, input_sha256: str,
                 expected_frames: int, expected_time_ns: float) -> None:
        existing = self.data["items"].get(item_id)
        if existing and existing["status"] == "completed":
            if existing["input_sha256"] != input_sha256:
                raise StateDivergence(
                    f"Item {item_id} ja concluido com entrada diferente "
                    f"({existing['input_sha256'][:12]}... x {input_sha256[:12]}...). "
                    "Retomada abortada; nada foi apagado. Use nova execucao declarada "
                    "para protocolo diferente.")
            return
        self.data["items"][item_id] = {
            "status": "registered", "input_sha256": input_sha256,
            "expected_frames": int(expected_frames),
            "expected_time_ns": float(expected_time_ns)}
        self._save()

    def complete(self, item_id: str, output_path: str | Path,
                 frames: int, time_ns: float) -> dict:
        item = self.data["items"].get(item_id)
        if item is None:
            raise StateDivergence(f"Item {item_id} nao registrado; registre antes de concluir.")
        if item["status"] == "completed":
            raise StateDivergence(
                f"Item {item_id} ja concluido; conclusao repetida recusada para nao "
                "sobrescrever resultado. Nada foi alterado.")
        if frames != item["expected_frames"] or abs(time_ns - item["expected_time_ns"]) > 1e-9:
            raise StateDivergence(
                f"Item {item_id} incompleto/truncado: quadros {frames} (esperado "
                f"{item['expected_frames']}), tempo {time_ns} ns (esperado "
                f"{item['expected_time_ns']} ns). Nao marcado como concluido.")
        item.update({"status": "completed", "output_path": str(output_path),
                     "output_sha256": sha256_file(output_path),
                     "frames": int(frames), "time_ns": float(time_ns)})
        self._save()
        return item

    def verify_resume(self) -> dict:
        """Confere concluidos; devolve {completed: [...], pending: [...]}.

        Hash divergente ou arquivo ausente aborta (StateDivergence) sem apagar.
        """
        completed, pending = [], []
        for item_id, item in sorted(self.data["items"].items()):
            if item["status"] != "completed":
                pending.append(item_id)
                continue
            out = Path(item["output_path"])
            if not out.exists():
                raise StateDivergence(
                    f"Saida do item concluido {item_id} ausente: {out}. "
                    "Retomada abortada; nada foi apagado.")
            if sha256_file(out) != item["output_sha256"]:
                raise StateDivergence(
                    f"Hash da saida do item {item_id} diverge do registrado. "
                    "Retomada abortada; nada foi apagado nem sobrescrito.")
            completed.append(item_id)
        return {"completed": completed, "pending": pending}

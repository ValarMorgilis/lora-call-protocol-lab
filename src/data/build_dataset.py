r"""
Шаг 4: сборка обучающего датасета из сгенерированных пар.

Вход: .jsonl(ы) от generate_dataset.py (поля id/input/protocol/meta; записи с
'error' пропускаются). Выход: два файла в формате alpaca —
  train.jsonl: {"instruction": ..., "input": <расшифровка>, "output": <JSON протокола>}
  eval.jsonl:  то же для holdout-сплита.

Сплит детерминированный (seed), доля eval настраивается (--eval-frac 0.1).
Пропускаются: записи с 'error', пустые протоколы, дубликаты input (по хэшу).

Пример:
  python build_dataset.py --inputs D:\LLM\data\lora-lab\generated\protocols_v1.jsonl `
      --out-dir D:\LLM\data\lora-lab\dataset --eval-frac 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

INSTRUCTION = "Составь структурированный протокол звонка по его расшифровке."


def load_records(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        # utf-8-sig: терпим BOM (файлы, сохранённые PowerShell/Блокнотом)
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "error" in obj or not obj.get("protocol"):
                    continue  # брак генерации — в датасет не берём
                records.append(obj)
    return records


def to_alpaca(record: dict) -> dict:
    protocol_json = json.dumps(record["protocol"], ensure_ascii=False, indent=None)
    return {
        "instruction": INSTRUCTION,
        "input": record["input"],
        "output": protocol_json,
        "_meta": {"id": record.get("id"), "provider": record.get("meta", {}).get("provider")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка train/eval датасета (alpaca-формат)")
    parser.add_argument("--inputs", required=True,
                        help=".jsonl от generate_dataset.py (можно несколько через запятую)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--eval-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_paths = [Path(p.strip()) for p in args.inputs.split(",") if p.strip()]
    missing = [str(p) for p in input_paths if not p.exists()]
    if missing:
        sys.exit(f"Не найдены входные файлы: {missing}")

    records = load_records(input_paths)
    print(f"Загружено валидных записей: {len(records)}")
    if not records:
        sys.exit("Нет валидных записей — сначала прогнать generate_dataset.py.")

    # дедупликация по хэшу входа
    seen, unique = set(), []
    for rec in records:
        h = hashlib.sha256(rec["input"].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(rec)
    print(f"После дедупликации входа: {len(unique)}")

    samples = [to_alpaca(rec) for rec in unique]
    random.Random(args.seed).shuffle(samples)

    n_eval = max(1, int(len(samples) * args.eval_frac)) if len(samples) > 5 else 0
    eval_set, train_set = samples[:n_eval], samples[n_eval:]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train_set), ("eval", eval_set)]:
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for sample in part:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"{path}: {len(part)} записей")

    if not train_set or not eval_set:
        print("ВНИМАНИЕ: какой-то сплит пуст — проверьте объём данных.")


if __name__ == "__main__":
    main()
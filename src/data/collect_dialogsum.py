r"""
Коллектор №1: dialogsum-ru → сырьевой пул (диалоги целевых тем).

Из parquet d0rj/dialogsum-ru берёт записи с темами делового/бытового
поручения (телефонный звонок, собеседование, покупка, интервью, заказать еду),
нормализует маркеры реплик (#PersonN#: → Участник N:) и сохраняет как .txt.

Именование: <out-dir>\<NNNN>.txt (id в пайплайне = "dialogsum_<NNNN>").

Пример:
  python collect_dialogsum.py --parquet D:\LLM\data\lora-lab\sources\train-00000-of-00001-bcc43b46acda4001.parquet `
      --out-dir D:\LLM\data\lora-lab\raw\dialogsum --per-topic 120
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

DEFAULT_TOPICS = ["телефонный звонок", "собеседование", "покупка", "интервью", "заказать еду"]


def normalize_dialogue(text: str) -> str:
    """#PersonN#: → Участник N: (единый русскоязычный маркер реплики)."""
    text = re.sub(r"#Person(\d+)#", lambda m: f"Участник {m.group(1)}:", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Диалоги dialogsum-ru в сырьевой пул")
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--topics", default=",".join(DEFAULT_TOPICS),
                        help="Темы через запятую (нижний регистр, подстрока)")
    parser.add_argument("--per-topic", type=int, default=120, help="Максимум диалогов на тему")
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        sys.exit(f"Нет файла: {parquet_path}")

    topics = [t.strip().lower() for t in args.topics.split(",") if t.strip()]
    rows = pq.read_table(parquet_path).to_pylist()
    print(f"Записей в parquet: {len(rows):,}")

    by_topic: dict[str, list[str]] = {t: [] for t in topics}
    for row in rows:
        topic = str(row.get("topic", "")).lower()
        dialogue = normalize_dialogue(str(row.get("dialogue", "")))
        if not (args.min_chars <= len(dialogue) <= args.max_chars):
            continue
        for t in topics:
            if t in topic:
                by_topic[t].append(dialogue)
                break

    rng = random.Random(args.seed)
    selected: list[str] = []
    for t in topics:
        pool = by_topic[t]
        take = rng.sample(pool, min(args.per_topic, len(pool)))
        print(f"  тема «{t}»: suitable {len(pool):,}, беру {len(take)}")
        selected.extend(take)

    # дедупликация по хэшу
    seen, unique = set(), []
    for text in selected:
        h = hash(text)
        if h not in seen:
            seen.add(h)
            unique.append(text)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(unique, 1):
        (out_dir / f"{i:04d}.txt").write_text(text, encoding="utf-8")

    lens = [len(t) for t in unique]
    print(f"Сохранено {len(unique)} диалогов в {out_dir}")
    print(f"Длина: мин {min(lens)}, макс {max(lens)}, средняя {sum(lens)//len(lens)} симв.")


if __name__ == "__main__":
    main()
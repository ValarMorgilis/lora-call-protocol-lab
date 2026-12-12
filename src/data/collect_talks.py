r"""
Коллектор №3: транскрипции видеодокладов (VkVideo APM/Tech Event 2026) → сырьевой пул.

Читает .txt-расшифровки докладов, режет на куски 1.5–3k символов по границам
абзацев/предложений, анонимизирует (id вместо исходного имени со фамилией
спикера). Маппинг «id куска → исходный файл» сохраняется ЛОКАЛЬНО вне git
(--mapping-out); в пул попадают только обезличенные тексты.

Отбор кусков — round-robin по файлам (с потолком на доклад), чтобы длинные
доклады не затопили короткие: равное покрытие всех выступлений.

Именование: <out-dir>\<NNNN>.txt (id в пайплайне = "talks_<NNNN>").

Пример:
  python collect_talks.py `
      --dirs "C:\WorkArea\VkVideo\VkVideo_APMEvent2026\transcripts" "C:\WorkArea\VkVideo\VkVideo_TechEvent2026\transcripts" `
      --out-dir D:\LLM\data\lora-lab\raw\talks `
      --mapping-out D:\LLM\data\lora-lab\raw_talks_mapping.json --max-chunks 1000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯA-Z«(\[—\-\"“])")


def chunk_text(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Нарезка по абзацам; слишком длинные абзацы — по предложениям."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append("\n".join(buf))
        buf, buf_len = [], 0

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            sentences = SENTENCE_SPLIT.split(para)
            cur: list[str] = []
            cur_len = 0
            for sent in sentences:
                cur.append(sent)
                cur_len += len(sent) + 1
                if cur_len >= max_chars * 0.6:
                    chunks.append(" ".join(cur))
                    cur, cur_len = [], 0
            if cur and cur_len >= min_chars // 2:
                chunks.append(" ".join(cur))
            continue
        buf.append(para)
        buf_len += len(para) + 1
        if buf_len >= min_chars:
            flush()
    flush()
    return [c for c in chunks if min_chars <= len(c) <= max_chars + 800]


def main() -> None:
    parser = argparse.ArgumentParser(description="Куски транскрипций докладов в сырьевой пул")
    parser.add_argument("--dirs", nargs="+", required=True,
                        help="Каталоги с .txt-транскрипциями докладов")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mapping-out", required=True,
                        help="Локальный json маппинга id→исходный файл (вне git)")
    parser.add_argument("--max-chunks", type=int, default=1000)
    parser.add_argument("--min-chars", type=int, default=1500)
    parser.add_argument("--max-chars", type=int, default=3000)
    parser.add_argument("--per-file-cap", type=int, default=8,
                        help="Потолок кусков с одного доклада")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    txt_files: list[Path] = []
    for d in args.dirs:
        p = Path(d)
        if not p.is_dir():
            sys.exit(f"Каталог не найден: {p}")
        txt_files.extend(sorted(p.glob("*.txt")))
    print(f"Файлов .txt найдено: {len(txt_files)}")
    if not txt_files:
        sys.exit("Нет .txt-файлов.")

    # 1. Кузы по файлам (с потолком на доклад)
    per_file: dict[str, list[str]] = {}
    for f in txt_files:
        text = f.read_text(encoding="utf-8-sig", errors="replace").strip()
        if len(text) < args.min_chars:
            continue
        chunks = chunk_text(text, args.min_chars, args.max_chars)
        if chunks:
            per_file[f.stem] = chunks[:args.per_file_cap]
    print(f"Докладов с годными кусками: {len(per_file)} "
          f"(всего кусков-кандидатов: {sum(len(v) for v in per_file.values())})")
    if not per_file:
        sys.exit("Кандидатов нет.")

    # 2. Round-robin: по раунду один кусок с каждого доклада, доклады в случайном порядке
    rng = random.Random(args.seed)
    queues = {stem: chunks[:] for stem, chunks in per_file.items()}
    order = list(queues.keys())
    rng.shuffle(order)

    selected: list[tuple[str, str]] = []  # (stem, chunk)
    while len(selected) < args.max_chunks:
        progressed = False
        for stem in order:
            if queues.get(stem):
                selected.append((stem, queues[stem].pop(0)))
                progressed = True
                if len(selected) >= args.max_chunks:
                    break
        if not progressed:
            break  # все очереди пусты

    # 3. Сохранение + маппинг
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, dict] = {}
    for i, (stem, chunk) in enumerate(selected, 1):
        file_id = f"{i:04d}"
        (out_dir / f"{file_id}.txt").write_text(chunk, encoding="utf-8")
        src = next((f for f in txt_files if f.stem == stem), None)
        mapping[file_id] = {
            "source_file": str(src) if src else "",
            "event": src.parent.parent.name if src else "",
        }

    mapping_out = Path(args.mapping_out)
    mapping_out.parent.mkdir(parents=True, exist_ok=True)
    mapping_out.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    # статистика покрытия докладов
    covered = len({stem for stem, _ in selected})
    lens = [len(c) for _, c in selected]
    print(f"Сохранено {len(selected)} кусков (покрыто {covered}/{len(per_file)} докладов) "
          f"в {out_dir}")
    print(f"Маппинг id→исходник (локально, вне git): {mapping_out}")
    if lens:
        print(f"Длина: мин {min(lens)}, макс {max(lens)}, средняя {sum(lens)//len(lens)} симв.")


if __name__ == "__main__":
    main()
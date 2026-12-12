r"""
Шаг 2: сбор сырья — диалоги из открытого датасета (taiga subtitles, ru).

Читает parquet-шард (строки субтитров: file_id, episode, line_number, text),
группирует последовательные строки в «диалоговые куски» и сохраняет каждый как
отдельный .txt в каталог сырья. Формат выхода совместим с generate_dataset.py
(каталог .txt; id = имя файла без расширения).

Фильтрация кусков:
  - длина текста в заданном диапазоне [min_chars, max_chars];
  - разрыв по времени между соседними строками > gap_split_sec считается
    сменой сцены — кусок не разрезаем пополам, а начинаем новый;
  - детерминированный сэмпл через --seed (воспроизводимость датасета).

Пример:
  python collect_raw.py --parquet D:\LLM\data\lora-lab\sources\ru-00000-of-00002.parquet `
      --out-dir D:\LLM\data\lora-lab\raw --count 250 --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path


def parse_ts(ts: str) -> float:
    """'00:00:07,930' -> секунды (float). Пустое/битое значение -> 0.0."""
    try:
        h, m, rest = ts.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    except Exception:
        return 0.0


def clean_text(text: str) -> str:
    """Нормализация строки субтитров: пробелы, без music-разметок в скобках."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)  # [музыка], (шёпот) и т.п.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_rows(parquet_path: Path, limit_rows: int | None = None) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["file_id", "line_number", "start_time", "text", "series_title", "episode"])
    rows = table.to_pylist()
    if limit_rows:
        rows = rows[:limit_rows]
    # сортировка внутри каждого файла/серии по номеру строки
    rows.sort(key=lambda r: (r["file_id"], int(r["line_number"])))
    return rows


def build_dialogues(rows: list[dict], min_chars: int, max_chars: int,
                    gap_split_sec: float, max_lines: int) -> list[dict]:
    """Склейка последовательных строк в диалоги по правилам фильтрации."""
    dialogues = []
    current_lines: list[str] = []
    current_len = 0
    prev_key = None
    prev_end = 0.0

    def flush() -> None:
        nonlocal current_lines, current_len
        text = " ".join(current_lines).strip()
        if min_chars <= len(text) <= max_chars:
            dialogues.append({"text": text})
        current_lines, current_len = [], 0

    for row in rows:
        text = clean_text(str(row.get("text") or ""))
        if not text:
            continue
        key = (row["file_id"], str(row.get("episode") or ""))
        start = parse_ts(str(row.get("start_time") or ""))
        end = parse_ts(str(row.get("end_time") or ""))

        # новая сцена (разрыв по времени) или переполнение куска — фиксируем текущий
        scene_break = prev_key is not None and key != prev_key
        gap_break = (prev_key == key and prev_end > 0
                     and start - prev_end > gap_split_sec)
        overflow = current_lines and (current_len + len(text) > max_chars
                                      or len(current_lines) >= max_lines)
        if scene_break or gap_break or overflow:
            flush()

        current_lines.append(text)
        current_len += len(text) + 1
        prev_key, prev_end = key, end

    flush()
    return dialogues


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор диалогов из parquet-шарда таiga subtitles")
    parser.add_argument("--parquet", required=True, help="Путь к .parquet (ru-шард)")
    parser.add_argument("--out-dir", required=True, help="Каталог для .txt-диалогов")
    parser.add_argument("--count", type=int, default=250, help="Сколько диалогов сохранить")
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=3000)
    parser.add_argument("--gap-split-sec", type=float, default=8.0,
                        help="Разрыв больше N сек = смена сцены")
    parser.add_argument("--max-lines", type=int, default=40,
                        help="Максимум строк субтитров в одном диалоге")
    parser.add_argument("--limit-rows", type=int, default=None,
                        help="Прочитать только первые N строк parquet (для быстрой пробы)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parquet_path = Path(args.parquet)
    out_dir = Path(args.out_dir)
    if not parquet_path.exists():
        sys.exit(f"Файл не найден: {parquet_path}")

    print(f"Читаю {parquet_path.name} ...")
    rows = load_rows(parquet_path, args.limit_rows)
    print(f"Строк прочитано: {len(rows):,}")

    print("Склеиваю в диалоги ...")
    dialogues = build_dialogues(rows, args.min_chars, args.max_chars,
                                args.gap_split_sec, args.max_lines)
    print(f"Кусков после фильтрации: {len(dialogues):,}")
    if not dialogues:
        sys.exit("Ни один кусок не подошёл под фильтр — расслабьте min/max-chars.")

    rng = random.Random(args.seed)
    sample = rng.sample(dialogues, min(args.count, len(dialogues)))

    out_dir.mkdir(parents=True, exist_ok=True)
    # существующие файлы не перезаписываем (идемпотентность повторного запуска)
    existing = {p.stem for p in out_dir.glob("dialogue_*.txt")}
    saved = 0
    idx = 1
    for d in sample:
        while f"dialogue_{idx:04d}" in existing:
            idx += 1
        name = f"dialogue_{idx:04d}"
        (out_dir / f"{name}.txt").write_text(d["text"], encoding="utf-8")
        saved += 1
        idx += 1

    lengths = [len(d["text"]) for d in sample]
    print(f"Сохранено {saved} диалогов в {out_dir}")
    print(f"Длина: мин {min(lengths)}, макс {max(lengths)}, "
          f"средняя {sum(lengths)//len(lengths)} симв.")


if __name__ == "__main__":
    main()
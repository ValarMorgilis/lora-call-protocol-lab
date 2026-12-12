r"""
Коллектор №2: стенограммы Мосгордумы (duma_transcripts) → сырьевой пул.

Стримит JSONL из zip (без полной распаковки 1.19 GB), режет стенограммы
заседаний на куски 1.2–3.5k символов по границам предложений, приоритет —
кускам с маркерами заседания («слово предоставляется», «благодарю»,
«возражений нет», «принято», «решило» и т.п.). Сэмплирует --max-chunks кусков.

Именование: <out-dir>\<NNNN>.txt (id = "duma_<NNNN>").

Пример:
  python collect_duma.py --zip D:\LLM\data\lora-lab\sources\duma_transcripts.json.zip `
      --out-dir D:\LLM\data\lora-lab\raw\duma --max-chunks 400
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from pathlib import Path

MARKERS = [
    "слово предоставляется", "благодарю", "возражений нет", "прошу",
    "принято", "решило", "постановляю", "закона", "депутат", "уважаемые",
    "заседание", "повестка", "поправка", "голосование",
]

SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯA-Z««(—\-\"“])")


def chunk_text(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Нарезка на куски [min,max] символов по границам предложений."""
    sentences = SENTENCE_SPLIT.split(text)
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        # одно предложение длиннее макс — режем жёстко по пробелам
        if len(sent) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            words = sent.split(" ")
            buf = ""
            for w in words:
                if len(buf) + len(w) + 1 > max_chars:
                    chunks.append(buf)
                    buf = w + " "
                else:
                    buf += w + " "
            current, current_len = [buf.strip()], len(buf)
            continue
        current.append(sent)
        current_len += len(sent) + 1
        if current_len >= min_chars:
            chunks.append(" ".join(current))
            current, current_len = [], 0
    if current and current_len >= min_chars // 2:
        chunks.append(" ".join(current))
    return [c for c in chunks if min_chars <= len(c) <= max_chars + 500]


def marker_score(text: str) -> int:
    low = text.lower()
    return sum(1 for m in MARKERS if m in low)


def main() -> None:
    parser = argparse.ArgumentParser(description="Куски стенограмм Мосгордумы в сырьевой пул")
    parser.add_argument("--zip", required=True, help="Путь к duma_transcripts.json.zip")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-chunks", type=int, default=400)
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--max-chars", type=int, default=3500)
    parser.add_argument("--limit-lines", type=int, default=None,
                        help="Прочитать только первые N записей (проба)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.exists():
        sys.exit(f"Нет файла: {zip_path}")

    candidates: list[tuple[int, str]] = []  # (marker_score, text)
    seen_hashes: set[str] = set()

    with zipfile.ZipFile(zip_path) as zf:
        member = zf.infolist()[0].filename
        with zf.open(member) as fh:
            import io
            text_stream = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text_stream, 1):
                if args.limit_lines and lineno > args.limit_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(obj.get("text", "")).strip()
                if len(text) < args.min_chars:
                    continue
                for chunk in chunk_text(text, args.min_chars, args.max_chars):
                    score = marker_score(chunk)
                    if score == 0:
                        continue  # без маркеров заседания — не берём
                    h = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    candidates.append((score, chunk))
                if lineno % 50_000 == 0:
                    print(f"  обработано {lineno:,} записей, кандидатов: {len(candidates):,}")

    print(f"Кандидатов с маркерами после дедупликации: {len(candidates):,}")
    if not candidates:
        sys.exit("Кандидатов нет — расслабьте фильтры.")

    # приоритет: сначала куски с большим числом маркеров, внутри — случайный сэмпл
    rng = random.Random(args.seed)
    candidates.sort(key=lambda x: -x[0])
    top = candidates[:args.max_chunks * 5]
    rng.shuffle(top)
    selected = [c for _, c in top[:args.max_chunks]]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, chunk in enumerate(selected, 1):
        (out_dir / f"{i:04d}.txt").write_text(chunk, encoding="utf-8")

    lens = [len(c) for c in selected]
    scores = [marker_score(c) for c in selected]
    print(f"Сохранено {len(selected)} кусков в {out_dir}")
    print(f"Длина: мин {min(lens)}, макс {max(lens)}, средняя {sum(lens)//len(lens)} симв.")
    print(f"Маркеров на кусок: мин {min(scores)}, средняя {sum(scores)/len(scores):.1f}")


if __name__ == "__main__":
    main()
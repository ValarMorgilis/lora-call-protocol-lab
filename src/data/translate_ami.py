r"""
Переводчик AMI-встреч EN→RU: сырьё «реальная встреча + эталонный протокол».

Читает csv AMI (id, dialogue, summary), переводит стенограммы встреч на русский
и раскладывает результат:
  - переведённые диалоги режутся на куски 1.5–3k символов по границам реплик
    и кладутся в сырьевой пул: <out-dir>\<NNNN>.txt (id = "ami_<NNNN>");
  - переведённые summary (эталонные протоколы встреч) — в --summaries-out
    как стилевой референс (в обучение не идут, нужны для оценки/промптов).

Два режима перевода:
  --mode api    через llm_client (ANTHROPIC/OPENAI/GEMINI — см. его докстринг);
  --mode local  локальная Qwen2.5-7B-Instruct на GPU (--load-in-4bit для QLoRA-памяти).

Resume: состояние переводов хранится в <out-dir>\_translate_state.json —
прерванный прогон продолжается с места остановки (принцип --resume ингеста).

Пример:
  python translate_ami.py --csv D:\LLM\data\lora-lab\sources\ami\train.csv `
      --out-dir D:\LLM\data\lora-lab\raw\ami_ru `
      --summaries-out D:\LLM\data\lora-lab\references\ami_summary_ru `
      --mode api --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

SYSTEM_PROMPT = (
    "Ты — профессиональный переводчик деловых стенограмм. Переведи фрагмент "
    "стенограммы встречи с английского на русский язык. Сохрани маркеры спикеров "
    "(Speaker A: и т.п.), смысл, термины и порядок реплик. Ничего не добавляй "
    "и не пропускай. Выводи только перевод, без пояснений."
)

MAX_SEGMENT_CHARS = 6000   # фрагмент исходника на один вызов перевода
POOL_MIN, POOL_MAX = 1500, 3000


def split_into_segments(dialogue: str, max_chars: int = MAX_SEGMENT_CHARS) -> list[str]:
    """Режем стенограмму на сегменты ≤ max_chars по границам реплик (перенос строки)."""
    lines = dialogue.split("\n")
    segments, current = [], []
    current_len = 0
    for line in lines:
        # одна реплика длиннее лимита — режем жёстко
        if len(line) > max_chars:
            if current:
                segments.append("\n".join(current))
                current, current_len = [], 0
            for i in range(0, len(line), max_chars):
                segments.append(line[i:i + max_chars])
            continue
        current.append(line)
        current_len += len(line) + 1
        if current_len >= max_chars * 0.7:
            segments.append("\n".join(current))
            current, current_len = [], 0
    if current:
        segments.append("\n".join(current))
    return [s for s in segments if s.strip()]


def chunk_translation(text: str) -> list[str]:
    """Перевод режем на пул-куски по границам реплик (Участник X:).

    ВАЖНО (баг от 2026-12-11, найдено при разборе AMI-прогона): прежняя версия
    отбрасывала буферы длиннее POOL_MAX+1500 целиком — а модель-переводчик часто
    склеивает реплики в одну строку (сегмент до 6k символов без переносов), и
    такие куски молча терялись (~78% переведённого текста не доходило до пула).
    Теперь буфер принудительно сбрасывается ПЕРЕД тем как превысить POOL_MAX,
    а одиночные строки длиннее POOL_MAX режутся жёстко — потери только у хвоста
    короче POOL_MIN (он в пул не идёт by design).
    """
    lines = text.split("\n")
    chunks, buf, buf_len = [], [], 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append("\n".join(buf))
            buf, buf_len = [], 0

    for line in lines:
        # одиночная строка длиннее лимита — режем жёстко по символам
        while len(line) > POOL_MAX:
            if buf:
                flush()  # накопленное сначала сбрасываем отдельным куском
            chunks.append(line[:POOL_MAX])
            line = line[POOL_MAX:]
        # строка не влезает в остаток лимита — сбрасываем буфер ДО добавления
        if buf_len + len(line) + 1 > POOL_MAX and buf:
            flush()
        buf.append(line)
        buf_len += len(line) + 1
        if buf_len >= POOL_MIN:
            flush()
    flush()  # хвост: короткий (<POOL_MIN) отфильтруется ниже

    return [c for c in chunks if POOL_MIN <= len(c) <= POOL_MAX]


def postprocess(text: str) -> str:
    """Speaker A: → Участник A: (даже если модель оставила английский маркер)."""
    text = re.sub(r"Speaker\s+([A-Z])\s*:", r"Участник \1:", text)
    return text.strip()


# ---------------------------------------------------------------- режимы перевода

class ApiTranslator:
    name = "api"

    def __init__(self, provider=None, model=None):
        from llm_client import get_client
        self.client = get_client(provider=provider, model=model)
        print(f"Переводчик: API {self.client.provider}/{self.client.model}")

    def translate(self, text: str) -> str:
        return postprocess(self.client.generate(system=SYSTEM_PROMPT, user=text))


class LocalTranslator:
    name = "local"

    def __init__(self, model_path: str, gpu: int = 0, load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=quant,
            torch_dtype=torch.bfloat16, device_map={"": gpu}, attn_implementation="sdpa",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(f"Переводчик: локальная {model_path} (gpu={gpu}, 4bit={load_in_4bit})")

    def translate(self, text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                ids, max_new_tokens=2500, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        translated = self.tokenizer.decode(
            out[0][ids.shape[-1]:], skip_special_tokens=True
        )
        return postprocess(translated)


# ---------------------------------------------------------------- состояние (resume)

def load_state(state_path: Path) -> dict:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {}


def save_state(state_path: Path, state: dict) -> None:
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description="Перевод AMI-встреч EN→RU в сырьевой пул")
    parser.add_argument("--csv", required=True, help="AMI train.csv/validation.csv/test.csv")
    parser.add_argument("--out-dir", required=True, help="Куда класть переведённые куски (raw\\ami_ru)")
    parser.add_argument("--summaries-out", required=True, help="Куда класть переведённые summary (референс)")
    parser.add_argument("--mode", choices=["api", "local"], default="api")
    parser.add_argument("--provider", default=None, help="Для api: anthropic|openai|google|local (local — OpenAI-совместимый сервер из llm_client)")
    parser.add_argument("--model-path", default=r"D:\LLM\LLM_models\Qwen2.5-7B-Instruct",
                        help="Для local: путь к весам")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Только первые N встреч (проба)")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        sys.exit(f"Нет файла: {csv_path}")

    out_dir = Path(args.out_dir)
    summaries_dir = Path(args.summaries_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "_translate_state.json"

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]
    print(f"Встреч в csv: {len(rows)}")

    if args.mode == "api":
        translator = ApiTranslator(provider=args.provider)
    else:
        translator = LocalTranslator(args.model_path, args.gpu, args.load_in_4bit)

    state = load_state(state_path)
    chunk_counter = max((int(k.split("_")[1]) for k in state if k.startswith("chunk_")), default=0)
    done_meetings = 0

    for idx, row in enumerate(rows, 1):
        meeting_id = str(row["id"])
        dialogue = str(row.get("dialogue", "")).strip()
        summary = str(row.get("summary", "")).strip()
        if not dialogue:
            continue

        m_state = state.get(meeting_id)
        if m_state and m_state.get("status") == "done":
            done_meetings += 1
            continue

        print(f"[{idx}/{len(rows)}] встреча {meeting_id}: перевод {len(dialogue)} симв. ...",
              end=" ", flush=True)
        t0 = time.time()

        if m_state and m_state.get("status") == "partial":
            segments = m_state["segments"]
            translated_segments = m_state["translated"]
        else:
            segments = split_into_segments(dialogue)
            translated_segments = []

        try:
            for si in range(len(translated_segments), len(segments)):
                translated_segments.append(translator.translate(segments[si]))
                # сохраняем прогресс внутри встречи
                state[meeting_id] = {"status": "partial", "segments": segments,
                                     "translated": translated_segments}
                save_state(state_path, state)
        except Exception as e:  # noqa: BLE001 — прервали перевод, resume продолжит
            print(f"\n  Прервано на сегменте {len(translated_segments)}/{len(segments)}: {e}")
            state[meeting_id] = {"status": "partial", "segments": segments,
                                 "translated": translated_segments}
            save_state(state_path, state)
            sys.exit(1)

        full_translation = "\n".join(translated_segments)

        # summary → стилевой референс
        if summary:
            try:
                summary_ru = translator.translate(summary)
                (summaries_dir / f"ami_summary_{meeting_id}.txt").write_text(summary_ru, encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                print(f"\n  warning: summary не переведён: {e}")

        # диалог → пул-куски
        for chunk in chunk_translation(full_translation):
            chunk_counter += 1
            (out_dir / f"{chunk_counter:04d}.txt").write_text(chunk, encoding="utf-8")
            state[f"chunk_{chunk_counter:04d}"] = {"meeting": meeting_id}

        state[meeting_id] = {"status": "done", "segments": segments,
                             "translated": translated_segments}
        save_state(state_path, state)
        done_meetings += 1
        print(f"ok за {time.time() - t0:.0f} с (сегментов: {len(segments)})")

    print("-" * 60)
    print(f"Готово. Переведено встреч: {done_meetings}, кусков в пуле: ~{chunk_counter}")
    print(f"Пул: {out_dir} | Референс summary: {summaries_dir}")


if __name__ == "__main__":
    main()
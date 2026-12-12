r"""
Пайплайн генерации instruction-пар «сырая расшифровка звонка → структурированный протокол».

Вход (--input), один из форматов:
  - каталог .txt-файлов: каждый файл = одна расшифровка (имя файла без расширения = id);
  - .jsonl-файл: построчно {"id": "...", "text": "расшифровка..."} (id может отсутствовать).

Выход (--output, .jsonl), построчно:
  {"id": ..., "input": <расшифровка>, "protocol": {...валидированный JSON...},
   "meta": {"provider": ..., "model": ..., "prompt_version": ..., "generated_at": ...}}

Свойства:
  - resume: уже сгенерированные id пропускаются (как --resume у вашего продакшн-ингета);
  - валидация: ответ модели должен быть строгим JSON с обязательными полями;
    при невалидном JSON — до PARSER_RETRIES повторных вызовов, иначе запись помечается
    "error" и не попадает в датасет (но пишется в лог для отбраковки);
  - провайдер-агностичность: --provider anthropic|openai|google (по умолчанию авто).

Запуск (пример):
  python generate_dataset.py --input D:\LLM\data\lora-lab\raw `
      --output D:\LLM\data\lora-lab\generated\protocols_v1.jsonl --limit 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).parent))
from llm_client import LLMError, get_client  # noqa: E402

PROMPT_VERSION = "v1"
PARSER_RETRIES = 2  # повторные вызовы, если модель вернула невалидный JSON

REQUIRED_FIELDS = {
    "summary": str,
    "participants": list,
    "decisions": list,
    "deadlines": list,
    "open_questions": list,
}

PROMPT_PATH = Path(__file__).parent / "prompts" / f"protocol_generation_{PROMPT_VERSION}.txt"
SYSTEM_PROMPT = (
    "Ты — ассистент, извлекающий структурированный протокол звонка из расшифровки. "
    "Отвечаешь строго валидным JSON по заданной схеме, без какого-либо текста вокруг JSON."
)


# ---------------------------------------------------------------- валидация

def extract_json(text: str) -> Optional[dict]:
    """Достать JSON-объект из ответа модели (терпит ```json-обёртки и преамбулы)."""
    text = text.strip()
    # убираем markdown-обёртку, если модель её всё же добавила
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # если есть преамбула — пробуем срез от первой { до последней }
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def validate_protocol(data: dict) -> list[str]:
    """Проверить схему протокола. Возвращает список нарушений (пусто = ок)."""
    problems = []
    for field, expected_type in REQUIRED_FIELDS.items():
        if field not in data:
            problems.append(f"нет поля '{field}'")
        elif not isinstance(data[field], expected_type):
            problems.append(f"поле '{field}' не {expected_type.__name__}")
    if isinstance(data.get("summary"), str) and len(data["summary"].strip()) < 10:
        problems.append("summary слишком короткий (<10 символов)")
    for i, p in enumerate(data.get("participants", []) or []):
        if not isinstance(p, dict) or "name" not in p:
            problems.append(f"participants[{i}] без поля 'name'")
            break
    for i, d in enumerate(data.get("deadlines", []) or []):
        if not isinstance(d, dict) or "task" not in d:
            problems.append(f"deadlines[{i}] без поля 'task'")
            break
    return problems


# ---------------------------------------------------------------- вход/выход

def load_inputs(input_path: Path) -> list[dict]:
    """Прочитать сырые расшифровки: каталог .txt или .jsonl.

    Все чтения — с utf-8-sig (терпим BOM от PowerShell/Блокнота).
    """
    records = []
    if input_path.is_dir():
        # Рекурсивно: пул устроен подкаталогами по источникам (taiga/, dialogsum/,
        # duma/, talks/, ami_ru/...). id = "<подкаталог>_<имя файла>" — уникальны
        # между источниками. Файлы с "_" в начале имени (состояния/маппинги) — служебные.
        for txt in sorted(input_path.rglob("*.txt")):
            if txt.name.startswith("_"):
                continue
            text = txt.read_text(encoding="utf-8-sig").strip()
            if not text:
                continue
            rel = txt.relative_to(input_path)
            rid = "_".join(rel.parts[:-1] + (rel.stem,)) if len(rel.parts) > 1 else rel.stem
            records.append({"id": rid, "text": text})
    elif input_path.suffix == ".jsonl":
        with input_path.open(encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rec_id = str(obj.get("id", f"line-{lineno}"))
                records.append({"id": rec_id, "text": str(obj["text"]).strip()})
    else:
        raise SystemExit(f"Непонятный формат входа: {input_path} (нужен каталог .txt или .jsonl)")
    return records


def load_done_ids(output_path: Path) -> set[str]:
    """Id уже успешно сгенерированных записей (для resume)."""
    done = set()
    if output_path.exists():
        with output_path.open(encoding="utf-8-sig") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" not in obj and obj.get("protocol"):
                    done.add(str(obj.get("id")))
    return done


# ---------------------------------------------------------------- основной прогон

def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация пар «расшифровка → протокол»")
    parser.add_argument("--input", required=True, help="Каталог .txt или .jsonl с расшифровками")
    parser.add_argument("--output", required=True, help=".jsonl для результата")
    parser.add_argument("--provider", choices=["anthropic", "openai", "google", "local"], default=None,
                        help="Провайдер LLM (по умолчанию — авто; local = локальный "
                             "OpenAI-совместимый сервер, см. llm_client)")
    parser.add_argument("--model", default=None, help="Имя модели (иначе из окружения)")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число записей")
    parser.add_argument("--dry-run", action="store_true",
                        help="Только проверить вход и промпт, без вызовов API")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    records = load_inputs(input_path)
    if args.limit:
        records = records[:args.limit]

    print(f"Промпт: {PROMPT_PATH.name} ({PROMPT_VERSION})")
    print(f"Записей на входе: {len(records)}")
    if not records:
        raise SystemExit("Вход пуст — нечего генерировать.")

    if args.dry_run:
        sample = prompt_template.replace("{dialogue}", records[0]["text"][:500] + " [...]")
        print("\n--- DRY RUN: первый промпт (обрезан) ---\n" + sample[:1200])
        return

    client = get_client(provider=args.provider, model=args.model)
    print(f"Провайдер: {client.provider} / модель: {client.model}")

    done_ids = load_done_ids(output_path)
    if done_ids:
        print(f"Resume: уже готово {len(done_ids)} записей, они будут пропущены")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generated = skipped = failed = 0

    with output_path.open("a", encoding="utf-8") as out:
        for index, record in enumerate(records, 1):
            rec_id, text = record["id"], record["text"]
            if rec_id in done_ids:
                skipped += 1
                continue

            print(f"[{index}/{len(records)}] id={rec_id} ({len(text)} симв.) ... ", end="", flush=True)
            entry: dict[str, Any] = {
                "id": rec_id,
                "input": text,
                "meta": {
                    "provider": client.provider,
                    "model": client.model,
                    "prompt_version": PROMPT_VERSION,
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            }

            protocol = None
            last_problem = ""
            for attempt in range(1, PARSER_RETRIES + 2):
                try:
                    user_prompt = prompt_template.replace("{dialogue}", text)
                    raw_answer = client.generate(system=SYSTEM_PROMPT, user=user_prompt)
                except LLMError as e:
                    last_problem = f"ошибка API: {e}"
                    break  # сетевые/квотные ошибки не ретраим здесь — они уже ретраились внутри
                data = extract_json(raw_answer)
                if data is None:
                    last_problem = "модель вернула невалидный JSON"
                    print(f"\n  попытка {attempt}: невалидный JSON, повторяю ...")
                    continue
                problems = validate_protocol(data)
                if problems:
                    last_problem = "; ".join(problems)
                    print(f"\n  попытка {attempt}: нарушения схемы ({last_problem}), повторяю ...")
                    continue
                protocol = data
                break

            if protocol is not None:
                entry["protocol"] = protocol
                generated += 1
                print("ok")
            else:
                entry["error"] = last_problem or "неизвестная ошибка"
                failed += 1
                print(f"FAIL: {entry['error']}")

            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()

    print("-" * 60)
    print(f"Готово. Сгенерировано: {generated}, пропущено (resume): {skipped}, "
          f"ошибок: {failed}. Файл: {output_path}")
    if failed:
        print("Записи с 'error' останутся в файле — они нужны для отбраковки/анализа промпта.")


if __name__ == "__main__":
    main()
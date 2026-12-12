r"""
Общие утилиты для оценки (шаг 9): извлечение JSON из сырого вывода модели,
валидация схемы протокола и нормализация текста.

Используется и field_metrics.py (детерминированные метрики), и llm_judge.py
(парсинг ответа судьи). Только stdlib — можно гонять в любом окружении.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

# Схема протокола из prompts/protocol_generation_v1.txt
PROTOCOL_FIELDS = ("summary", "participants", "decisions", "deadlines", "open_questions")

_WORD_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+")


def extract_json(text: str) -> Optional[Any]:
    """Достать JSON-объект из сырого текста модели.

    Модели (особенно база без дообучения) любят оборачивать ответ в ```json ... ```,
    добавлять пояснения до/после или ломать кавычки. Строгий json.loads здесь не
    годится — сначала пробуем его, затем режем текст от первой "{" до последней "}"
    (в т.ч. внутри markdown-_fence), затем чиним типичные огрехи (запятые перед "}/"]").
    Возвращаем None, если распарсить нечего.
    """
    if not text or not text.strip():
        return None

    def _try(candidate: str) -> Optional[Any]:
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, (dict, list)) else None
        except json.JSONDecodeError:
            pass
        # чиним «висячие» запятые перед закрывающими скобками — частый огрех
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        if fixed != candidate:
            try:
                obj = json.loads(fixed)
                return obj if isinstance(obj, (dict, list)) else None
            except json.JSONDecodeError:
                pass
        return None

    direct = _try(text.strip())
    if direct is not None:
        return direct

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return _try(text[start:end + 1])
    return None


def validate_protocol(obj: Any) -> dict[str, Any]:
    """Проверить протокол на соответствие схеме. Не бросает исключений.

    Возвращает {"ok": bool, "errors": [...]} — список конкретных огрехов
    (для отчёта: «модель часто забывает deadlines» видно сразу).
    """
    errors: list[str] = []
    if not isinstance(obj, dict):
        return {"ok": False, "errors": ["корень не object"]}

    for field in PROTOCOL_FIELDS:
        if field not in obj:
            errors.append(f"нет поля '{field}'")

    if "summary" in obj and not isinstance(obj["summary"], str):
        errors.append("'summary' не строка")

    if "participants" in obj:
        if not isinstance(obj["participants"], list):
            errors.append("'participants' не список")
        else:
            for i, p in enumerate(obj["participants"]):
                if not isinstance(p, dict) or "name" not in p:
                    errors.append(f"participants[{i}] не object с полем 'name'")

    for field in ("decisions", "open_questions"):
        if field in obj:
            val = obj[field]
            if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
                errors.append(f"'{field}' не список строк")

    if "deadlines" in obj:
        dl = obj["deadlines"]
        if not isinstance(dl, list):
            errors.append("'deadlines' не список")
        else:
            for i, d in enumerate(dl):
                if not isinstance(d, dict) or "task" not in d or "deadline" not in d:
                    errors.append(f"deadlines[{i}] не object с полями 'task'/'deadline'")

    return {"ok": not errors, "errors": errors}


def normalize_text(text: str) -> str:
    """Нижний регистр, ё→е, схлопывание пробелов — для сравнения строк."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).lower().replace("ё", "е")).strip()


def tokenize(text: str) -> list[str]:
    """Токены для bag-of-words метрик (слова + числа, юникод-буквы)."""
    return _WORD_RE.findall(normalize_text(text))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0  # оба пустые — идентичны
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def token_similarity(a: set, b: set) -> float:
    """Мера похожести наборов токенов для soft-match: max(Jaccard, containment).

    Containment (|A∩B| / min(|A|,|B|)) ловит типичный случай: модель добавляет к
    формулировке эталона уточняющие слова («Оформить полис» → «Согласовано
    оформление полиса») — Jaccard при этом падает из-за роста объединённого
    множества, а containment остаётся высоким. Для одинаковых наборов = 1.0.
    """
    if not a and not b:
        return 1.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return max(jaccard(a, b), inter / min(len(a), len(b)))


def bag_f1(pred_tokens: list[str], ref_tokens: list[str]) -> dict[str, float]:
    """Token-level precision/recall/F1 (множества слов)."""
    p_set, r_set = set(pred_tokens), set(ref_tokens)
    if not p_set and not r_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    inter = len(p_set & r_set)
    precision = inter / len(p_set) if p_set else 0.0
    recall = inter / len(r_set) if r_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def load_jsonl(path: Any) -> list[dict]:
    """Прочитать .jsonl, терпя BOM и пустые строки."""
    from pathlib import Path
    records = []
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Any, records: list[dict]) -> None:
    from pathlib import Path
    with Path(path).open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
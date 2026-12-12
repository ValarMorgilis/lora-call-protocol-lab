r"""
Шаг 9 (часть 2): LLM-as-judge, pairwise A/B (base vs fine-tuned) через API.

Судья — внешняя модель (Claude/GPT/Gemini через llm_client, провайдер-агностично),
локальный GPU не трогает. На каждый пример получает расшифровку звонка и ДВА
протокола (A и B), оценивает по критериям и выбирает победителя:

  - faithfulness — нет ли выдуманных фактов (главный критерий для этой задачи);
  - completeness — все ли содержательные элементы расшифровки попали в протокол;
  - structure    — корректность JSON-схемы и форматирование;
  - style        — нейтрально-деловой стиль, отсутствие мусора.

Выход судьи — строгий JSON (парсится через common.extract_json, терпим огрехи).
Агрегация: win-rate A/B/tie, средние баллы и баллы по критериям.

Файл пар (.jsonl), одна строка — один пример:
  {"id": ..., "transcript": <расшифровка>, "protocol_a": <JSON-строка или object>,
   "protocol_b": <...>}
Собрать его можно из eval.jsonl + двух файлов предсказаний:
  python llm_judge.py --build-pairs --ref ..\..\data\.. \
      --pred-a base_predictions.jsonl --pred-b ft_predictions.jsonl --out pairs.jsonl

Прогон (нужен API-ключ; без него — --dry-run на мок-судье):
  python llm_judge.py --pairs pairs.jsonl --out judge_report_v1.json
  python llm_judge.py --pairs pairs.jsonl --both-orders   # 2 прогона A/B+B/A против position bias

Судья — сам агент (человек-в-цикле, без API):
  python llm_judge.py --pairs pairs.jsonl --export-agent agent_pairs.md
      → пары выгружаются в читаемый markdown; агент читает его и пишет вердикты
        в verdicts.jsonl построчно:
        {"id": ..., "winner": "A"|"B"|"tie", "score_a": 0-100, "score_b": 0-100,
         "criteria": {"faithfulness": {"a": .., "b": ..}, ...}, "comment": "..."}
  python llm_judge.py --pairs pairs.jsonl --from-verdicts verdicts.jsonl --out report.json
      → вердикты агрегируются тем же кодом, что и API-судейские.

Примечание: для честного A/B порядок протоколов в файле пар должен быть
случайным на каждый пример (см. --shuffle при сборке) — иначе судья систематически
предпочитает первого.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))  # llm_client лежит в src/data

from common import extract_json, load_jsonl, write_jsonl  # noqa: E402

JUDGE_SYSTEM = """Ты — строгий судья, сравнивающий два структурированных протокола телефонного звонка, составленных из одной и той же расшифровки.

Критерии оценки (каждый 0-100):
1. faithfulness — факты строго из расшифровки; выдуманные имена, сроки, решения резко снижают балл.
2. completeness — все содержательные элементы расшифровки (решения, задачи, сроки, вопросы) отражены в протоколе.
3. structure — корректный JSON по схеме (summary, participants, decisions, deadlines, open_questions); невалидный JSON = низкий балл.
4. style — нейтрально-деловой стиль, без эмодзи, оценок и мусора.

Ответь СТРОГО валидным JSON без markdown-обёрток и пояснений:
{
  "scores": {"A": <0-100>, "B": <0-100>},
  "criteria": {
    "faithfulness": {"A": <0-100>, "B": <0-100>},
    "completeness": {"A": <0-100>, "B": <0-100>},
    "structure":    {"A": <0-100>, "B": <0-100>},
    "style":        {"A": <0-100>, "B": <0-100>}
  },
  "winner": "A" | "B" | "tie",
  "comment": "<1-2 предложения: почему>"
}"""

JUDGE_USER_TEMPLATE = """Расшифровка звонка:
---
{transcript}
---

Протокол A:
{protocol_a}

Протокол B:
{protocol_b}

Оцени по критериям и выбери победителя. Ответ — только JSON."""


# ---------- мок-судья для обкатки пайплайна без API-ключа ----------

class MockJudge:
    """Детерминированный «судья» с тем же интерфейсом: winner по хэшу содержимого.

    Нужен, чтобы проверить весь пайплайн (пары → запрос → парсинг → агрегация)
    до появления API-ключа; цифры, которые он выдаёт, — НЕ результат оценки.
    """

    provider = "mock"
    model = "mock-judge-v1"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def generate(self, system: str, user: str) -> str:
        import hashlib
        h = int(hashlib.sha256((str(self.seed) + user).encode("utf-8")).hexdigest(), 16)
        winner = ["A", "B", "tie"][h % 3]
        base_a, base_b = 60 + h % 30, 55 + (h >> 8) % 30
        if winner == "B":
            base_b += 10
        elif winner == "A":
            base_a += 10
        return json.dumps({
            "scores": {"A": base_a, "B": base_b},
            "criteria": {c: {"A": base_a, "B": base_b}
                         for c in ("faithfulness", "completeness", "structure", "style")},
            "winner": winner,
            "comment": "mock-судья: детерминированный псевдослучайный вердикт ( smoke-проверка пайплайна )",
        }, ensure_ascii=False)


# ---------- нормализация протокола в текст для судьи ----------

def protocol_to_text(proto) -> str:
    if isinstance(proto, str):
        parsed = extract_json(proto)
        proto = parsed if parsed is not None else proto
    if isinstance(proto, (dict, list)):
        return json.dumps(proto, ensure_ascii=False, indent=2)
    return str(proto)


# ---------- сбор пар из eval + двух предсказаний ----------

def build_pairs(ref_path: Path, pred_a_path: Path, pred_b_path: Path,
                shuffle_seed: int | None) -> list[dict]:
    refs = load_jsonl(ref_path)
    preds_a, preds_b = load_jsonl(pred_a_path), load_jsonl(pred_b_path)

    def index_by_id(preds):
        by_id = {}
        for i, p in enumerate(preds):
            key = str(p["id"]) if "id" in p else f"pos_{i}"
            by_id[key] = p
        return by_id

    idx_a, idx_b = index_by_id(preds_a), index_by_id(preds_b)
    pairs = []
    for i, r in enumerate(refs):
        key = str(r.get("_meta", {}).get("id", r.get("id"))) if ("id" in r or "_meta" in r) else f"pos_{i}"
        pa = idx_a.get(key, preds_a[i] if i < len(preds_a) else None)
        pb = idx_b.get(key, preds_b[i] if i < len(preds_b) else None)
        if pa is None or pb is None:
            continue
        transcript = r.get("input") or pa.get("input") or ""
        a_text = protocol_to_text(pa.get("output", ""))
        b_text = protocol_to_text(pb.get("output", ""))
        swapped = False
        if shuffle_seed is not None:  # случайный порядок A/B против position bias
            coin = random.Random(f"{shuffle_seed}:{key}").random() < 0.5
            if coin:
                a_text, b_text = b_text, a_text
                swapped = True
        # swapped=True: в файле A — это на самом деле pred-b, а B — pred-a. Без этого флага
        # win-rate A/B теряет привязку к моделям (судья видит перемешанный порядок).
        pairs.append({"id": key, "transcript": transcript, "swapped": swapped,
                      "protocol_a": a_text, "protocol_b": b_text})
    return pairs


# ---------- прогон судьи ----------

def judge_one(client, pair: dict, swap: bool = False) -> dict:
    """Один вызов судьи. swap=True — поменять A/B местами в промпте (для --both-orders).

    Результат всегда в «координатах моделей»: A = pred-a (первый файл), B = pred-b,
    даже если в файле пар порядок был перемешан (pair["swapped"]).
    """
    a, b = pair["protocol_a"], pair["protocol_b"]
    if swap:
        a, b = b, a  # вердикты ниже переразворачиваются
    user = JUDGE_USER_TEMPLATE.format(transcript=pair.get("transcript", ""),
                                      protocol_a=a, protocol_b=b)
    raw = client.generate(JUDGE_SYSTEM, user)
    verdict = extract_json(raw)
    if not isinstance(verdict, dict) or "winner" not in verdict:
        return {"id": pair.get("id"), "parse_error": True, "raw_head": str(raw)[:300]}

    winner = str(verdict.get("winner", "")).strip().lower()[:4]
    winner = {"a": "A", "b": "B", "ti": "tie"}.get(winner, winner)
    # разворачиваем: (1) если промпт был перемешан вручную (swap); (2) если pair["swapped"]
    invert = swap != bool(pair.get("swapped"))  # XOR: обе причины меняют адресацию
    if invert:
        winner = {"A": "B", "B": "A"}.get(winner, winner)

    scores = verdict.get("scores") or {}
    score_a = _num(scores.get("A"))
    score_b = _num(scores.get("B"))
    if invert:
        score_a, score_b = score_b, score_a
    out = {
        "id": pair.get("id"), "parse_error": False, "winner": winner,
        "score_a": score_a, "score_b": score_b,
        "comment": verdict.get("comment", ""),
        "criteria": {},
    }
    for crit, vals in (verdict.get("criteria") or {}).items():
        if isinstance(vals, dict):
            ca, cb = _num(vals.get("A")), _num(vals.get("B"))
            if invert:
                ca, cb = cb, ca
            out["criteria"][crit] = {"a": ca, "b": cb}
    return out


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def invert_verdict(v: dict) -> dict:
    """Перевести вердикт из видимых A/B в координаты моделей (A↔B), сохраняя id/комментарий."""
    out = dict(v)
    out["winner"] = {"A": "B", "B": "A"}.get(v.get("winner"), v.get("winner"))
    out["score_a"], out["score_b"] = v.get("score_b"), v.get("score_a")
    crit = v.get("criteria") or {}
    out["criteria"] = {c: {"a": vals.get("b"), "b": vals.get("a")} if isinstance(vals, dict) else vals
                       for c, vals in crit.items()}
    return out


def aggregate_judge(results: list[dict]) -> dict:
    ok = [r for r in results if not r.get("parse_error")]
    n = len(ok)
    agg = {
        "n_examples": len(results),
        "n_judged": n,
        "parse_errors": len(results) - n,
        "wins_a": sum(r["winner"] == "A" for r in ok),
        "wins_b": sum(r["winner"] == "B" for r in ok),
        "ties": sum(r["winner"] == "tie" for r in ok),
    }
    with_second = [r for r in ok if "consistent" in r]
    if with_second:  # режим --both-orders: доля примеров с одинаковым вердиктом в обоих порядках
        agg["consistent_rate"] = sum(r["consistent"] for r in with_second) / len(with_second)
    if n:
        agg["win_rate_a"] = agg["wins_a"] / n
        agg["win_rate_b"] = agg["wins_b"] / n
        sa = [r["score_a"] for r in ok if r.get("score_a") is not None]
        sb = [r["score_b"] for r in ok if r.get("score_b") is not None]
        if sa:
            agg["mean_score_a"] = sum(sa) / len(sa)
        if sb:
            agg["mean_score_b"] = sum(sb) / len(sb)
        crit_names = sorted({c for r in ok for c in r.get("criteria", {})})
        agg["criteria_mean"] = {}
        for c in crit_names:
            ca = [r["criteria"][c]["a"] for r in ok if r["criteria"].get(c, {}).get("a") is not None]
            cb = [r["criteria"][c]["b"] for r in ok if r["criteria"].get(c, {}).get("b") is not None]
            agg["criteria_mean"][c] = {
                "mean_a": sum(ca) / len(ca) if ca else None,
                "mean_b": sum(cb) / len(cb) if cb else None,
            }
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-judge pairwise A/B (API)")
    parser.add_argument("--pairs", help="файл пар .jsonl")
    parser.add_argument("--out", default=None, help="отчёт .json")
    # режим сборки пар:
    parser.add_argument("--build-pairs", action="store_true",
                        help="собрать pairs.jsonl из --ref + --pred-a + --pred-b и выйти")
    parser.add_argument("--ref", help="eval.jsonl (эталон, для --build-pairs)")
    parser.add_argument("--pred-a", help="предсказания модели A (обычно base)")
    parser.add_argument("--pred-b", help="предсказания модели B (обычно fine-tuned)")
    parser.add_argument("--shuffle-seed", type=int, default=42,
                        help="seed случайного порядка A/B при сборке пар")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="не перемешивать порядок A/B (только для отладки)")
    # прогон:
    parser.add_argument("--provider", default=None, help="anthropic|openai|google (иначе авто)")
    parser.add_argument("--model", default=None, help="имя модели судьи")
    parser.add_argument("--both-orders", action="store_true",
                        help="каждый пример судить дважды (A/B и B/A); при расхождении — inconsistent")
    parser.add_argument("--dry-run", action="store_true",
                        help="мок-судья без API: обкатать пайплайн (результат — фикция)")
    parser.add_argument("--export-agent", default=None, metavar="MD",
                        help="выгрузить пары в markdown для судьи-агента и выйти")
    parser.add_argument("--from-verdicts", default=None, metavar="JSONL",
                        help="агрегировать вердикты, написанные агентом вручную "
                             "(вместо вызова судьи)")
    parser.add_argument("--limit", type=int, default=None, help="судить только первые N примеров")
    args = parser.parse_args()

    # ---- режим «судья — агент»: агрегация внешних вердиктов ----
    if args.from_verdicts:
        verdicts = load_jsonl(args.from_verdicts)
        # Агент писал вердикты в ВИДИМЫХ координатах A/B (файл пар перемешан).
        # Если передан --pairs, приводим вердикты к координатам моделей по флагу swapped.
        if args.pairs:
            swapped = {str(p.get("id")): bool(p.get("swapped"))
                       for p in load_jsonl(args.pairs)}
            verdicts = [invert_verdict(v) if swapped.get(str(v.get("id"))) else v
                        for v in verdicts]
        agg = aggregate_judge(verdicts)
        print("=== Итог pairwise A/B (вердикты агента) ===")
        print("  A = pred-a, B = pred-b (координаты моделей, перемешивание раскручено)")
        for k, v in agg.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
        report = {
            "judge": "agent-manual",
            "coordinates": "A=pred-a, B=pred-b",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "aggregate": agg,
            "per_example": verdicts,
        }
        if args.out:
            Path(args.out).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Отчёт: {args.out}")
        return

    # ---- режим «судья — агент»: выгрузка пар для ручного разбора ----
    if args.export_agent:
        if not args.pairs:
            sys.exit("Для --export-agent нужен --pairs")
        pairs = load_jsonl(args.pairs)
        if args.limit:
            pairs = pairs[:args.limit]
        with Path(args.export_agent).open("w", encoding="utf-8") as f:
            f.write("# Пары для оценки агентом-судьёй\n\n")
            f.write("Критерии (каждый 0-100): faithfulness (нет выдуманных фактов), "
                    "completeness (все элементы расшифровки отражены), structure (корректная "
                    "JSON-схема протокола), style (нейтрально-деловой).\n")
            f.write("Вердикт на пример: winner A|B|tie + баллы; формат verdicts.jsonl — в docstring llm_judge.py.\n\n")
            for i, pair in enumerate(pairs, 1):
                f.write(f"---\n\n## Пример {i} (id={pair.get('id')})\n\n")
                f.write(f"### Расшифровка\n\n{pair.get('transcript', '')}\n\n")
                f.write(f"### Протокол A\n\n{pair.get('protocol_a', '')}\n\n")
                f.write(f"### Протокол B\n\n{pair.get('protocol_b', '')}\n\n")
        print(f"Пары выгружены для агента: {args.export_agent} ({len(pairs)} примеров)")
        return

    # ---- режим сборки пар ----
    if args.build_pairs:
        for p in (args.ref, args.pred_a, args.pred_b):
            if not p:
                sys.exit("Для --build-pairs нужны --ref, --pred-a и --pred-b")
        pairs = build_pairs(Path(args.ref), Path(args.pred_a), Path(args.pred_b),
                            None if args.no_shuffle else args.shuffle_seed)
        write_jsonl(args.pairs or "pairs.jsonl", pairs)
        print(f"Пар собрано: {len(pairs)} → {args.pairs or 'pairs.jsonl'}")
        return

    if not args.pairs:
        sys.exit("Укажите --pairs (или соберите их через --build-pairs)")
    pairs = load_jsonl(args.pairs)
    if args.limit:
        pairs = pairs[:args.limit]

    if args.dry_run:
        client = MockJudge()
        print("РЕЖИМ DRY-RUN: мок-судья, цифры не являются оценкой качества!")
    else:
        from llm_client import get_client  # src/data/llm_client.py
        client = get_client(provider=args.provider, model=args.model)
        print(f"Судья: {client.provider} / {client.model}")

    results = []
    for i, pair in enumerate(pairs, 1):
        if args.both_orders:
            r1 = judge_one(client, pair, swap=False)
            r2 = judge_one(client, pair, swap=True)
            if not r1.get("parse_error") and not r2.get("parse_error"):
                # judge_one при swap=True уже разворачивает вердикт во вторую систему
                # координат, так что оба winner'а referring к (protocol_a vs protocol_b):
                # согласованность = совпадение вердиктов в обоих порядках.
                r1["second_order"] = r2
                r1["consistent"] = r1["winner"] == r2["winner"]
            results.append(r1)
        else:
            results.append(judge_one(client, pair))
        print(f"  [{i}/{len(pairs)}] id={pair.get('id')}: "
              f"{results[-1].get('winner', 'parse_error')}")

    agg = aggregate_judge(results)
    print("\n=== Итог pairwise A/B ===")
    for k, v in agg.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")

    report = {
        "judge": f"{client.provider}/{client.model}",
        "dry_run": args.dry_run,
        "both_orders": args.both_orders,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "aggregate": agg,
        "per_example": results,
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Отчёт: {args.out}")


if __name__ == "__main__":
    main()
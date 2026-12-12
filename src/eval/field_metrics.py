r"""
Шаг 9 (часть 1): детерминированные метрики по полям протокола — без API и GPU.

Сравнивает предсказания модели с эталоном (eval.jsonl от build_dataset.py)
по схеме протокола prompts/protocol_generation_v1.txt:

  - json_valid_rate     — доля ответов, распарсившихся в JSON и прошедших схему;
  - summary             — token-level F1 (bag-of-words) + char-level similarity;
  - participants        — F1 по именам (нормализованным), org — справочно;
  - decisions / open_questions — soft-match по токенной похожести
    (max(Jaccard, containment), порог --threshold), затем precision/recall/F1;
  - deadlines           — парим task'и по Jaccard, срок засчитывается при точном
    совпадении после нормализации (или обоих null).

Почему soft-match, а не exact: формулировки у модели и эталона всегда немного
разные; точное сравнение давало бы ~0 F1 даже у.good-ответа. Порог Jaccard —
прозрачный компромисс, вынесен в CLI.

Входные форматы (.jsonl):
  --ref  eval.jsonl:      {"instruction", "input", "output": "<JSON протокола>", "_meta"}
  --pred predictions.jsonl: {"id"?, "input"|"transcript", "output": "<текст модели>"}
Предсказания и эталоны матчатся по id (если есть) иначе по порядку строк.

Пример:
  python field_metrics.py --ref D:\LLM\data\lora-lab\dataset\eval.jsonl `
      --pred D:\LLM\data\lora-lab\adapters\qwen25_7b_v1\predictions.jsonl `
      --out report_fields_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    bag_f1, extract_json, load_jsonl, normalize_text, token_similarity, tokenize,
    validate_protocol, write_jsonl,
)


# ---------- сравнение отдельных полей ----------

def score_summary(pred_proto: dict, ref_proto: dict) -> dict:
    pred_tokens = tokenize(pred_proto.get("summary", ""))
    ref_tokens = tokenize(ref_proto.get("summary", ""))
    f1 = bag_f1(pred_tokens, ref_tokens)
    char_sim = SequenceMatcher(
        None, normalize_text(pred_proto.get("summary", "")),
        normalize_text(ref_proto.get("summary", ""))).ratio()
    return {**f1, "char_similarity": char_sim}


def score_participants(pred_proto: dict, ref_proto: dict) -> dict:
    def names(proto):
        out = set()
        for p in proto.get("participants") or []:
            if isinstance(p, dict):
                n = normalize_text(p.get("name", ""))
                if n:
                    out.add(n)
        return out

    pred_names, ref_names = names(pred_proto), names(ref_proto)
    f1 = bag_f1(sorted(pred_names), sorted(ref_names))  # токены уже нормализованы
    return {**f1, "pred_count": len(pred_names), "ref_count": len(ref_names)}


def _soft_match_f1(pred_items: list[str], ref_items: list[str], threshold: float) -> dict:
    """Жадное матчиование элементов по токенному Jaccard >= threshold."""
    pred_toks = [set(tokenize(x)) for x in pred_items]
    ref_toks = [set(tokenize(x)) for x in ref_items]

    pairs = []  # (sim, i_pred, i_ref) — сортируем по убыванию
    for i, pt in enumerate(pred_toks):
        for j, rt in enumerate(ref_toks):
            sim = token_similarity(pt, rt)
            if sim >= threshold:
                pairs.append((sim, i, j))
    pairs.sort(key=lambda x: -x[0])

    used_p, used_r, matched = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            matched += 1

    precision = matched / len(pred_items) if pred_items else (1.0 if not ref_items else 0.0)
    recall = matched / len(ref_items) if ref_items else (1.0 if not pred_items else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "matched": matched, "pred_count": len(pred_items), "ref_count": len(ref_items)}


def _close_token(a: str, b: str) -> bool:
    """Слова «почти равны»: точное совпадение или высокая посимвольная близость.

    Ловит морфологию: «пятницы» ≈ «пятница», «октябре» ≈ «октября».
    """
    if a == b:
        return True
    if len(a) >= 3 and len(b) >= 3 and SequenceMatcher(None, a, b).ratio() >= 0.8:
        return True
    return False


def _tokens_covered(small: set[str], big: set[str]) -> bool:
    """Все слова меньшего набора находят себе пару в большем (инъективно)."""
    used: set[str] = set()
    for token in small:
        for candidate in big:
            if candidate not in used and _close_token(token, candidate):
                used.add(candidate)
                break
        else:
            return False
    return True


def _deadline_equal(pd: str, rd: str) -> bool:
    """Сроки совпадают по смыслу, а не посимвольно.

    Точное сравнение было слишком строгим: «до пятницы» vs «пятница», «пятница до обеда»
    vs «до обеда пятница» — один и тот же срок, но ratio/строки не совпадают. Правила:
      - оба пустые (null) — совпадают;
      - одна строка содержит другую;
      - SequenceMatcher >= 0.8;
      - все слова меньшего набора покрыты словами большего (с нечётким сравнением слов).
    """
    if not pd and not rd:
        return True
    if not pd or not rd:
        return False
    if pd == rd or pd in rd or rd in pd:
        return True
    if SequenceMatcher(None, pd, rd).ratio() >= 0.8:
        return True
    pt, rt = set(tokenize(pd)), set(tokenize(rd))
    if not pt or not rt:
        return False
    small, big = (pt, rt) if len(pt) <= len(rt) else (rt, pt)
    return _tokens_covered(small, big)


def score_deadlines(pred_proto: dict, ref_proto: dict, threshold: float) -> dict:
    """Парим task'и по Jaccard; срок верен при равной нормализованной строке или обоих null."""
    def items(proto):
        out = []
        for d in proto.get("deadlines") or []:
            if isinstance(d, dict):
                out.append((str(d.get("task", "")), normalize_text(d.get("deadline") or "")))
        return out

    pred_items, ref_items = items(pred_proto), items(ref_proto)
    pred_toks = [set(tokenize(t)) for t, _ in pred_items]
    ref_toks = [set(tokenize(t)) for t, _ in ref_items]

    pairs = []
    for i, pt in enumerate(pred_toks):
        for j, rt in enumerate(ref_toks):
            sim = token_similarity(pt, rt)
            if sim >= threshold:
                pairs.append((sim, i, j))
    pairs.sort(key=lambda x: -x[0])

    used_p, used_r = set(), set()
    matched = deadline_ok = 0
    for _, i, j in pairs:
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        matched += 1
        pd, rd = pred_items[i][1], ref_items[j][1]
        if _deadline_equal(pd, rd):
            deadline_ok += 1

    precision = matched / len(pred_items) if pred_items else (1.0 if not ref_items else 0.0)
    recall = matched / len(ref_items) if ref_items else (1.0 if not pred_items else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"task_precision": precision, "task_recall": recall, "task_f1": f1,
            "deadline_accuracy": (deadline_ok / matched) if matched else 0.0,
            "matched": matched}


# ---------- оценка примера и агрегация ----------

def score_example(pred_text: str, ref_protocol: dict, threshold: float) -> dict:
    parsed = extract_json(pred_text)
    result: dict = {"json_valid": parsed is not None and isinstance(parsed, dict)}
    if parsed is None or not isinstance(parsed, dict):
        result.update({"schema_ok": False, "fields": {},
                       "errors": ["не удалось распарсить JSON"]})
        return result

    validity = validate_protocol(parsed)
    result["schema_ok"] = validity["ok"]
    result["errors"] = validity["errors"]

    fields: dict[str, dict] = {}
    if isinstance(parsed.get("summary"), str):
        fields["summary"] = score_summary(parsed, ref_protocol)
    if "participants" in parsed and "participants" in ref_protocol:
        fields["participants"] = score_participants(parsed, ref_protocol)
    for field in ("decisions", "open_questions"):
        pv, rv = parsed.get(field), ref_protocol.get(field)
        if isinstance(pv, list) and isinstance(rv, list):
            fields[field] = _soft_match_f1(
                [str(x) for x in pv], [str(x) for x in rv], threshold)
    if "deadlines" in parsed and "deadlines" in ref_protocol:
        fields["deadlines"] = score_deadlines(parsed, ref_protocol, threshold)

    result["fields"] = fields
    return result


def aggregate(results: list[dict]) -> dict:
    n = len(results)
    agg: dict = {
        "n_examples": n,
        "json_valid_rate": sum(r["json_valid"] for r in results) / n if n else 0.0,
        "schema_ok_rate": sum(r.get("schema_ok", False) for r in results) / n if n else 0.0,
    }
    field_names = sorted({f for r in results for f in r.get("fields", {})})
    agg["fields"] = {}
    for fname in field_names:
        per = [r["fields"][fname] for r in results if fname in r.get("fields", {})]
        merged = {"count": len(per)}
        for key in ("f1", "precision", "recall", "char_similarity",
                    "task_f1", "deadline_accuracy"):
            vals = [m[key] for m in per if key in m]
            if vals:
                merged[f"mean_{key}"] = sum(vals) / len(vals)
        agg["fields"][fname] = merged
    return agg


def match_records(preds: list[dict], refs: list[dict]) -> list[tuple[dict, dict]]:
    """Матчинг по id, иначе позиционный (с предупреждением при несовпадении длины)."""
    if preds and refs and "id" in preds[0] and "id" in refs[0]:
        ref_by_id = {}
        for r in refs:
            mid = r.get("_meta", {}).get("id", r.get("id"))
            if mid is not None:
                ref_by_id[str(mid)] = r
        pairs, skipped = [], 0
        for p in preds:
            r = ref_by_id.get(str(p.get("id")))
            if r is None:
                skipped += 1
                continue
            pairs.append((p, r))
        if skipped:
            print(f"ВНИМАНИЕ: {skipped} предсказаний без пары в эталоне — пропущены")
        return pairs

    if len(preds) != len(refs):
        print(f"ВНИМАНИЕ: предсказаний {len(preds)} != эталонов {len(refs)}; "
              f"матчу по порядку, лишние игнорируются")
    return list(zip(preds, refs))


def main() -> None:
    parser = argparse.ArgumentParser(description="F1/метрики по полям протокола (без API/GPU)")
    parser.add_argument("--ref", required=True, help="eval.jsonl (эталонные протоколы)")
    parser.add_argument("--pred", required=True,
                        help="predictions.jsonl: {'id'?, 'input', 'output': <текст модели>}")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="порог токенного Jaccard для soft-match (дефолт 0.5)")
    parser.add_argument("--out", default=None, help="куда сохранить отчёт (.json)")
    parser.add_argument("--details", default=None, help="куда сохранить попримерную раскладку (.jsonl)")
    args = parser.parse_args()

    refs = load_jsonl(args.ref)
    preds = load_jsonl(args.pred)

    # эталонный протокол достаём из строки output eval.jsonl
    ref_records = []
    for r in refs:
        proto = extract_json(r.get("output", ""))
        if not isinstance(proto, dict):
            print(f"ВНИМАНИЕ: эталон id={r.get('_meta', {}).get('id')} не парсится — пропуск")
            continue
        ref_records.append({**r, "_protocol": proto})

    pairs = match_records(preds, ref_records)
    if not pairs:
        sys.exit("Нет ни одной пары (предсказание, эталон) — проверьте форматы файлов.")

    results = []
    for p, r in pairs:
        pred_text = p.get("output") or p.get("prediction") or p.get("response") or ""
        res = score_example(pred_text, r["_protocol"], args.threshold)
        res["id"] = p.get("id", r.get("_meta", {}).get("id"))
        results.append(res)

    agg = aggregate(results)
    print("\n=== Метрики по полям протокола ===")
    print(f"  примеров: {agg['n_examples']}, json_valid_rate={agg['json_valid_rate']:.3f}, "
          f"schema_ok_rate={agg['schema_ok_rate']:.3f}")
    for fname, m in agg["fields"].items():
        line = "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in m.items())
        print(f"  {fname}: {line}")

    report = {"threshold": args.threshold, "aggregate": agg,
              "per_example_head": results[:10]}
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Отчёт: {args.out}")
    if args.details:
        write_jsonl(args.details, results)
        print(f"Поприммерная раскладка: {args.details}")


if __name__ == "__main__":
    main()
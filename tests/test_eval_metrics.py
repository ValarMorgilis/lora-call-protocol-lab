r"""
Юнит-тесты eval-метрик и судьи — чистый Python, без GPU и API.

Запуск:  python tests\test_eval_metrics.py   (из каталога lora-call-protocol-lab)

Проверяют:
  - extract_json: чистый JSON, markdown-_fence, пояснения вокруг, висячая запятая;
  - validate_protocol: корректная схема и типовые огрехи;
  - field_metrics: идеальный предсказатель → F1≈1; мусорный/пустой → низкие;
    soft-match ловит перефразированные решения;
  - llm_judge: MockJudge проходит весь пайплайн (judge_one → aggregate) и
    --both-orders даёт consistent_rate.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src" / "eval"))

from common import extract_json, normalize_text, tokenize, validate_protocol  # noqa: E402
import field_metrics as fm  # noqa: E402
import llm_judge as lj  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"ПРОВАЛ: {name} {detail}"
    PASS += 1
    print(f"  ok: {name}")


GOOD_PROTOCOL = {
    "summary": "Клиент уточнил условия страховки автомобиля и согласился на оформление.",
    "participants": [{"name": "Клиент", "org": None}, {"name": "Менеджер", "org": "Страховая"}],
    "decisions": ["Оформить полис КАСКО на автомобиль"],
    "deadlines": [{"task": "Прислать водительное удостоверение", "deadline": "до пятницы"}],
    "open_questions": ["Включён ли uninsured-rios в базовый тариф"],
}


def test_extract_json() -> None:
    obj = extract_json('{"a": 1}')
    check("чистый JSON", obj == {"a": 1})

    fenced = extract_json('Вот протокол:\n```json\n{"a": [1, 2]}\n```\nНадеюсь, помог!')
    check("markdown-_fence + пояснения", fenced == {"a": [1, 2]})

    trailing = extract_json('{"a": 1, "b": 2,}')
    check("висячая запятая починена", trailing == {"a": 1, "b": 2})

    check("мусор → None", extract_json("Sorry, I can't help with that.") is None)
    check("пустота → None", extract_json("") is None)


def test_validate_protocol() -> None:
    check("корректная схема", validate_protocol(GOOD_PROTOCOL)["ok"])
    broken = {"summary": "текст", "participants": [{"org": "X"}], "decisions": "не список"}
    errors = validate_protocol(broken)["errors"]
    check("огрехи найдены", not validate_protocol(broken)["ok"] and len(errors) >= 3, str(errors))


def test_field_metrics() -> None:
    import json

    ref_text = json.dumps(GOOD_PROTOCOL, ensure_ascii=False)

    # идеальный предсказатель
    perfect = fm.score_example(ref_text, GOOD_PROTOCOL, threshold=0.5)
    check("идеал: json_valid+schema", perfect["json_valid"] and perfect["schema_ok"])
    check("идеал: summary F1 = 1", perfect["fields"]["summary"]["f1"] == 1.0)
    check("идеал: decisions F1 = 1", perfect["fields"]["decisions"]["f1"] == 1.0)

    # перефразированный, но содержательный ответ
    paraphrase = {
        "summary": "Клиент обсудил условия страховки автомобиля и подтвердил оформление полиса.",
        "participants": [{"name": "клиент", "org": None}, {"name": "менеджер страховой", "org": None}],
        "decisions": ["Оформление полиса КАСКО на автомобиль согласовано"],
        "deadlines": [{"task": "Прислать водительское удостоверение", "deadline": "до пятницы"}],
        "open_questions": [],
    }
    pp = fm.score_example(json.dumps(paraphrase, ensure_ascii=False), GOOD_PROTOCOL, threshold=0.5)
    check("перефраз: summary F1 > 0.5", pp["fields"]["summary"]["f1"] > 0.5,
          str(pp["fields"]["summary"]))
    check("перефраз: decisions засчитан soft-match",
          pp["fields"]["decisions"]["f1"] >= 1.0, str(pp["fields"]["decisions"]))
    check("перефраз: deadlines task+deadline верны",
          pp["fields"]["deadlines"]["task_f1"] == 1.0
          and pp["fields"]["deadlines"]["deadline_accuracy"] == 1.0,
          str(pp["fields"]["deadlines"]))

    # пустой/мусорный предсказатель
    junk = fm.score_example("Извините, я не могу это сделать.", GOOD_PROTOCOL, threshold=0.5)
    check("мусор: json_valid=False", not junk["json_valid"])
    agg = fm.aggregate([perfect, pp, junk])
    check("агрегат: json_valid_rate = 2/3", abs(agg["json_valid_rate"] - 2 / 3) < 1e-9)
    check("агрегат: summary средняя F1 > 0.7", agg["fields"]["summary"]["mean_f1"] > 0.7)

    # сроки: семантическое сравнение, а не посимвольное
    check("deadline: «до пятницы» ≈ «пятница»", fm._deadline_equal("до пятницы", "пятница"))
    check("deadline: оба null", fm._deadline_equal("", ""))
    check("deadline: null vs срок — не равны", not fm._deadline_equal("", "пятница"))
    check("deadline: разные сроки не равны", not fm._deadline_equal("завтра", "в следующем году"))
    check("deadline: перестановка слов", fm._deadline_equal("пятница до обеда", "до обеда пятница"))


def test_llm_judge_pipeline() -> None:
    pair = {"id": "t1", "transcript": "Расшифровка звонка ...",
            "protocol_a": '{"summary": "A"}', "protocol_b": '{"summary": "B"}'}

    r1 = lj.judge_one(lj.MockJudge(seed=1), pair, swap=False)
    check("judge_one: вердикт распарсен", not r1.get("parse_error") and r1["winner"] in ("A", "B", "tie"))
    check("judge_one: баллы на месте", r1["score_a"] is not None and r1["score_b"] is not None)

    # разворот вердикта при swap проверяем детерминированным судьёй, всегда говорящим "A"
    class FixedJudge:
        provider, model = "fixed", "fixed"

        def generate(self, system, user):
            return '{"scores": {"A": 70, "B": 60}, "winner": "A", "comment": "x"}'

    r1 = lj.judge_one(FixedJudge(), pair, swap=False)
    r2 = lj.judge_one(FixedJudge(), pair, swap=True)
    check("swap: вердикт 'A' развёрнут в 'B'", r1["winner"] == "A" and r2["winner"] == "B",
          f"{r1['winner']} vs {r2['winner']}")

    # перемешивание в build_pairs: судья всегда говорит "A" (видимый), но координаты моделей
    # должны быть инвертированы для swapped-примеров
    swapped_pair = {**pair, "swapped": True}
    r3 = lj.judge_one(FixedJudge(), swapped_pair)
    check("pair.swapped=True: 'A' → координаты модели 'B'", r3["winner"] == "B",
          r3["winner"])
    check("pair.swapped=True: баллы тоже перевёрнуты",
          r3["score_a"] == 60 and r3["score_b"] == 70,
          f"{r3['score_a']}/{r3['score_b']}")
    r4 = lj.judge_one(FixedJudge(), swapped_pair, swap=True)
    check("swapped + swap: два переворота → снова 'A'", r4["winner"] == "A", r4["winner"])

    inv = lj.invert_verdict({"id": "x", "winner": "A", "score_a": 80, "score_b": 55,
                             "criteria": {"style": {"a": 1, "b": 2}}})
    check("invert_verdict: winner/баллы/критерии", inv["winner"] == "B"
          and inv["score_a"] == 55 and inv["score_b"] == 80
          and inv["criteria"]["style"] == {"a": 2, "b": 1})

    results = [lj.judge_one(lj.MockJudge(seed=s), pair) for s in range(6)]
    agg = lj.aggregate_judge(results)
    check("агрегат: все 6 засчитаны", agg["n_judged"] == 6 and agg["parse_errors"] == 0)
    total_wins = agg["wins_a"] + agg["wins_b"] + agg["ties"]
    check("агрегат: все вердикты посчитаны", total_wins == 6)

    # build_pairs со shuffle детерминирован
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ref = [{"instruction": "x", "input": "транскрипт", "output": "{}",
                "_meta": {"id": "1"}}]
        pred_a = [{"id": "1", "input": "транскрипт", "output": '{"summary": "A"}'}]
        pred_b = [{"id": "1", "input": "транскрипт", "output": '{"summary": "B"}'}]
        for name, data in (("ref.jsonl", ref), ("a.jsonl", pred_a), ("b.jsonl", pred_b)):
            (td / name).write_text(
                "\n".join(__import__("json").dumps(x, ensure_ascii=False) for x in data),
                encoding="utf-8")
        pairs1 = lj.build_pairs(td / "ref.jsonl", td / "a.jsonl", td / "b.jsonl", shuffle_seed=42)
        pairs2 = lj.build_pairs(td / "ref.jsonl", td / "a.jsonl", td / "b.jsonl", shuffle_seed=42)
        check("build_pairs: детерминирован при одном seed", pairs1 == pairs2)
        check("build_pairs: протоколы на месте",
              len(pairs1) == 1 and pairs1[0]["protocol_a"] and pairs1[0]["protocol_b"])


if __name__ == "__main__":
    print("== test_eval_metrics ==")
    test_extract_json()
    test_validate_protocol()
    test_field_metrics()
    test_llm_judge_pipeline()
    print(f"\nВСЕ ТЕСТЫ ПРОЙДЕНЫ ({PASS} проверок)")
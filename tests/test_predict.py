r"""Тесты predict.py без GPU/модели: формат промпта, resume, make_record + CLI --dry-run.

Запуск:  python tests\test_predict.py   (из каталога lora-call-protocol-lab)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
LAB = HERE.parent
sys.path.insert(0, str(LAB / "src" / "inference"))

import predict  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"ПРОВАЛ: {name} {detail}"
    PASS += 1
    print(f"  ok: {name}")


def test_build_user_content() -> None:
    rec = {"instruction": "Составь протокол.", "input": "Участник 1: привет"}
    check("prompt = instruction + input", predict.build_user_content(rec) == "Составь протокол.\n\nУчастник 1: привет")
    check("без input — только instruction",
          predict.build_user_content({"instruction": "X"}) == "X")


def test_resume_and_record() -> None:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "predictions.jsonl"
        rec = {"instruction": "I", "input": "T", "_meta": {"id": "42"}}
        meta = {"model": "m"}

        # пустой файл → нечего пропускать
        check("resume: пустой файл", predict.load_done_ids(out) == set())

        with out.open("w", encoding="utf-8") as f:
            f.write(json.dumps(predict.make_record("42", rec, "текст протокола", meta),
                               ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": "43", "output": "  "}, ensure_ascii=False) + "\n")  # пустой output
            f.write("мусор-строка\n")  # невалидный JSON — терпим

        done = predict.load_done_ids(out)
        check("resume: готовый id учтён", done == {"42"}, str(done))

        made = predict.make_record("7", rec, "out", meta)
        check("make_record: структура", made["id"] == "7" and made["input"] == "I\n\nT"
              and made["output"] == "out" and made["_meta"] is meta)


def test_dry_run_cli() -> None:
    """CLI --dry-run на реальном eval.jsonl (без загрузки модели)."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "predictions.jsonl"
        r = subprocess.run(
            [sys.executable, str(LAB / "src" / "inference" / "predict.py"),
             "--dry-run", "--output", str(out)],
            capture_output=True, text=True, encoding="utf-8",
            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
        )
        check("dry-run exit 0", r.returncode == 0, r.stderr[-400:])
        check("dry-run видит датасет", "Датасет:" in r.stdout and "записей" in r.stdout)
        check("dry-run показывает промпт", "[system]" in r.stdout and "[user]" in r.stdout)


if __name__ == "__main__":
    print("== test_predict (без GPU) ==")
    test_build_user_content()
    test_resume_and_record()
    test_dry_run_cli()
    print(f"\nВСЕ ТЕСТЫ ПРОЙДЕНЫ ({PASS} проверок)")
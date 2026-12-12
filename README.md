# QLoRA: расшифровка телефонного звонка → структурированный протокол

Fine-tuning Qwen2.5-7B-Instruct под задачу извлечения структурированного протокола из сырой
расшифровки звонка (речь, оговорки, артефакты ASR, несколько спикеров). Выход — строгий JSON
фиксированной схемы, пригодный для CRM, а не «свободный текст».

```
{"summary": str,
 "participants": [{"name": str, "org": str|null}],
 "decisions": [str],
 "deadlines": [{"task": str, "deadline": str|null}],
 "open_questions": [str]}
```

## Что внутри

| Компонент | Файл | Назначение |
|---|---|---|
| Сбор сырья | `src/data/collect_*.py` | 5 источников: диалоги, стенограммы Думы, Taiga, интервью, AMI |
| Перевод AMI | `src/data/translate_ami.py` | EN→RU стенограммы встреч, чанкинг в сырьевой пул, resume |
| Генерация пар | `src/data/generate_dataset.py` | LLM генерирует протокол из расшифровки, валидация схемы, resume |
| Сборка датасета | `src/data/build_dataset.py` | alpaca-формат, фильтрация брака, дедуп, детерминированный сплит |
| Обучение | `src/training/train_lora.py` + yaml | QLoRA (NF4, r=16, α=32, all-linear), SFTTrainer, run_info.json |
| Инференс | `src/inference/predict.py` | eval.jsonl → predictions.jsonl, A/B `--predict-as ft\|base` |
| Метрики | `src/eval/field_metrics.py` | F1 по полям протокола (soft-match), json_valid, schema_ok |
| LLM-судья | `src/eval/llm_judge.py` | pairwise A/B, position-bias shuffle, `--dry-run`, режим «судья-агент» |
| Сервинг | `src/serving/server.py` | FastAPI, OpenAI-совместимый `/v1/chat/completions`, base+ft в одном процессе |
| Тесты | `tests/` | 46 проверок без GPU/API (метрики, судья, сервер, инференс) |

## Данные

- Сырьё: 3485 фрагментов из 5 источников (диалоги, стенограммы Думы, Taiga, интервью, AMI EN→RU).
- Генерация протоколов — локальная Qwen4-35B через OpenAI-совместимый endpoint (провайдер-агностичный
  `llm_client.py`, облачные Anthropic/OpenAI/Gemini тоже поддержаны).
- 999 валидных пар после отбраковки (1 невалидный JSON отсеян автоматически), дедуп по хэшу входа.
- Сплит: **train 900 / eval 99** (seed=42). Тяжёлые данные и веса в репозиторий не входят.

## Обучение

QLoRA Qwen2.5-7B-Instruct: 4-bit NF4 double-quant, bf16, LoRA r=16 / α=32 / all-linear,
grad accum 8, 2 эпохи, max_len 2048. Одна RTX 3090, пик ~6 GiB VRAM (smoke: 8.3–10.4 GiB).

| Метрика | Значение |
|---|---|
| train_runtime | 1128 с (~19 мин), 226 шагов |
| train_loss | 0.880 |
| eval_loss (holdout 99) | **0.795** |
| eval_mean_token_accuracy | **0.809** |

Адаптер: ~154 MB (safetensors), `run_info.json` с конфигом/версиями/плотом лосса.

## Результаты

### A/B на holdout (99 примеров, детерминированные метрики)

| Метрика | **LoRA (ft)** | BASE Qwen2.5-7B |
|---|---|---|
| json_valid_rate | **1.000** | 0.000 |
| schema_ok_rate | **1.000** | 0.000 |
| summary F1 | 0.493 | — |
| participants F1 | 0.692 | — |
| decisions F1 | 0.638 | — |
| open_questions F1 | 0.492 | — |
| deadlines task F1 | 0.657 | — |

База на тот же промпт выдаёт markdown-протокол и не парсится в JSON вообще — формат и есть
главный выигрыш адаптера (100% против 0%).

### LLM-as-judge, 99 blind-пар (движок Qwen4-35B, порядок A/B перемешан, `--both-orders`)

**Сравнение 1 — LoRA vs база** (A=база, B=ft). Согласованность судьи при двух порядках — **0.98**,
то есть вердиктам можно верить.

| | база | **LoRA** |
|---|---|---|
| побед | 1 | **98** |
| средний балл | 35.5 | **73.5** |
| structure | 15.7 | **91.2** |
| faithfulness | 58.7 | **76.9** |
| style | 58.0 | **87.5** |
| completeness | **66.4** | 65.9 |

Читается так: адаптер выигрывает почти всегда; разрыв в первую очередь по формату (`structure`)
и верности фактам (`faithfulness`); база лишь «многословнее» (`completeness` ≈ равно).

**Сравнение 2 — LoRA vs эталонная генерация** (A=ft, B=эталон). Согласованность судьи — **0.707**,
то есть в ~30% пар судья меняет вердикт при смене порядка: сравнение тонкое и шумное, выводы —
осторожные.

| | **LoRA** | эталон |
|---|---|---|
| побед | 33 | **65** |
| ничьих | 1 | 1 |
| средний балл | 69.8 | **74.6** |
| completeness | 66.2 | **76.0** |
| faithfulness | 72.6 | 74.2 |
| structure | **87.4** | 83.6 |
| style | **86.6** | 79.9 |

Трактовка: эталон **полнее** (ловит больше сроков и деталей), LoRA **чище по формату и стилю**,
по верности фактам почти паритет. Разрыв ~5 баллов из 100 — на границе шума судьи; ручная
разметка 15 пар (см. ниже) дала паритет 81.4 vs 81.3, что согласуется с «разрыв небольшой».

**Калибровка человеком (15 пар, ручной разбор):** ft 7 побед / эталон 5 / 3 ничьи,
средние 81.4 vs 81.3 — то есть на малой выборке разрыв не подтверждается. Поэтому итоговая
формулировка: *адаптер сопоставим с эталоном, но консервативнее по срокам*.

Примеры — в [`examples.md`](examples.md) и `results/`.

### Слабое место: deadlines, и что дал эксперимент v2

`deadlines` — единственное поле, где модель заметно консервативнее эталона: 25 из 99 примеров,
где в эталоне есть сроки, получают пустой список (ref=55 сроков против pred=21).

**Гипотеза:** модель недообучена → проверили абляцией `configs/qlora_qwen25_7b_v2.yaml`
(3 эпохи, lr 3e-4, остальное идентично).

| Метрика | v1 (2 эпохи, 2e-4) | v2 (3 эпохи, 3e-4) | Δ |
|---|---|---|---|
| eval_loss | 0.795 | **0.790** | −0.005 |
| eval token accuracy | 0.809 | 0.810 | +0.001 |
| deadlines task F1 | 0.657 | 0.677 | **+0.021** |
| deadline accuracy | 0.061 | 0.121 | **+0.061** |
| decisions F1 | 0.638 | 0.608 | −0.029 |
| open_questions F1 | 0.492 | 0.439 | −0.053 |
| participants F1 | 0.692 | 0.655 | −0.037 |
| summary F1 | 0.493 | 0.491 | −0.002 |

**Вывод — отрицательный результат, v2 не принят (champion остаётся v1).** Больше эпох почти
вдвое улучшают точность сроков, но просаживают все остальные поля: итоговый обмен невыгоден.
Гипотеза «недообучение» не подтвердилась — причина скорее в **шумном эталоне**: поле `deadlines`
генерировалось той же моделью, и в эталоне встречаются «сроки», которых в расшифровке нет.
Гоняться за таким сигналом бессмысленно, пока не будет ручной разметки сроков.
Кривая eval_loss при этом показательна: 0.7996 (эп. 1) → 0.7900 (эп. 2) → 0.8181 (эп. 3) —
переобучение с третьей эпохи, что и объясняет деградацию полей.

## Сервинг

```bash
python src/serving/server.py --adapter <путь к adapter> --gpu 0 --port 8123
```

OpenAI-совместимый API: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`.
При загруженном адаптере доступны **две модели одновременно** — `qwen2.5-7b-instruct` (база)
и `qwen2.5-7b-protocol-ft` (адаптер): A/B без перезапуска и второй загрузки.

Проверено: ft → 200 + валидный JSON (7.3 с), base → 200 + markdown, неизвестная модель → 404,
`stream=true` → 501 (см. «Известные ограничения»).

## Как воспроизвести

```bash
# 0. окружение
pip install -r requirements.txt

# 1. данные: генерация пар (любой OpenAI-совместимый endpoint)
python src/data/generate_dataset.py --input <raw_dir> --output generated/protocols_v1.jsonl \
    --provider local --limit 1000
python src/data/build_dataset.py --inputs generated/protocols_v1.jsonl --out-dir dataset --eval-frac 0.1

# 2. обучение
python src/training/train_lora.py --config src/training/configs/qlora_qwen25_7b_v1.yaml

# 3. оценка
python src/inference/predict.py --adapter <adapter> --predict-as ft --output eval_out/predictions_ft.jsonl
python src/inference/predict.py --adapter <adapter> --predict-as base --output eval_out/predictions_base.jsonl
python src/eval/field_metrics.py --ref dataset/eval.jsonl --pred eval_out/predictions_ft.jsonl

# 4. судья (API или режим «судья-агент»)
python src/eval/llm_judge.py --build-pairs --ref dataset/eval.jsonl \
    --pred-a eval_out/predictions_base.jsonl --pred-b eval_out/predictions_ft.jsonl --pairs pairs.jsonl
python src/eval/llm_judge.py --pairs pairs.jsonl --provider local --out judge_report.json

# 5. тесты (без GPU/API)
python tests/test_eval_metrics.py && python tests/test_predict.py && python tests/test_server_wiring.py
```

## Известные ограничения (окружение)

- **torch 2.14.1 cp315 × Python 3.15:** первая tensor-операция в неглавном потоке роняет процесс
  (pytorch#200779). Поэтому сервер генерирует в главном потоке, `stream=true` → 501.
- `apply_chat_template` в transformers 5.27 возвращает `BatchEncoding` (не тензор) — генерация
  через `generate(**enc)`.
- `PeftModel` не имеет `enable_adapters()` — переключение через `enable_adapter_layers()` /
  `disable_adapter_layers()`.

## Стек

Python 3.15, torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0, trl 1.20.0,
bitsandbytes 0.50.2, datasets 5.2.0, accelerate 1.16.0, FastAPI + uvicorn. Windows, нативно,
2× RTX 3090 (обучение — одна карта).

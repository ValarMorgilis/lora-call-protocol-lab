r"""
Шаг 5/7/8: QLoRA-обучение Qwen2.5-7B-Instruct под задачу «расшифровка звонка →
структурированный протокол». Стек: transformers + peft + trl SFTTrainer +
bitsandbytes (4-bit NF4, double quant).

Всё управляется yaml-конфигом (configs\qlora_qwen25_7b_v1.yaml); CLI — только
переопределения:

  python train_lora.py --config configs\qlora_qwen25_7b_v1.yaml            # полный прогон
  python train_lora.py --config configs\qlora_qwen25_7b_v1.yaml --smoke    # дымовой тест (40 шагов)
  python train_lora.py --config ... --gpu 1                                # на второй карте

После обучения:
  - адаптер LoRA + tokenizer сохраняются в output.dir\adapter;
  - run_info.json — конфиг, версии библиотек, лог лоссов (для README и MLflow позже).

Особенности под Windows/нативный запуск:
  - bf16 на Ampere (3090) — включён;
  - gradient checkpointing — экономия VRAM ценой ~20-30% скорости;
  - device_map={"": gpu} — вся модель на одной карте, вторая не трогается.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

HERE = Path(__file__).parent
DEFAULT_CONFIG = HERE / "configs" / "qlora_qwen25_7b_v1.yaml"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_alpaca_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def to_messages(record: dict, system_prompt: str) -> dict:
    """Alpaca-запись → сообщения для chat template (trl сам применит шаблон
    Qwen и оставит лосс только на ответе ассистента)."""
    user_content = record["instruction"]
    if record.get("input"):
        user_content += "\n\n" + record["input"]
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": record["output"]},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA-обучение (SFTTrainer)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="yaml-конфиг прогона")
    parser.add_argument("--smoke", action="store_true",
                        help="дымовой тест: 40 шагов, без eval/save — проверить VRAM и падение loss")
    parser.add_argument("--gpu", type=int, default=None, help="переопределить конфиг: индекс GPU")
    parser.add_argument("--output-dir", default=None, help="переопределить конфиг: куда сохранять")
    parser.add_argument("--resume-from", default=None, help="путь к чекпоинту для продолжения")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    physical_gpu = args.gpu if args.gpu is not None else cfg["model"]["gpu"]

    # SFTTrainer не поддерживает nn.DataParallel: если процессу видно >1 GPU, Trainer
    # оборачивает модель в DataParallel и падает. Поэтому до инициализации CUDA оставляем
    # видимой РОВНО одну карту: физический индекс physical_gpu → внутри процесса это cuda:0.
    # Вторая карта процессу не видна вообще = остаётся полностью свободной под другие задачи.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    gpu = 0
    output_dir = Path(args.output_dir or cfg["output"]["dir"])
    max_length = int(cfg["model"]["max_length"])
    system_prompt = cfg["data"].get("system_prompt", "")

    print(f"Конфиг: {args.config}")
    print(f"GPU: физическая {physical_gpu} (в процессе видна как cuda:0) | output: {output_dir} | max_length: {max_length}"
          + (" | SMOKE-РЕЖИМ" if args.smoke else ""))

    # transformers 5.x по умолчанию (use_kernels=None → True) подтягивает hub-кернелы
    # (kernels-community/rotary и т.п.) и требует сети: в оффлайне from_pretrained падает
    # с ValueError "not available in the local cache". Для обучения кернелы не нужны —
    # отключаем заранее. Переменная читается внутри from_pretrained, поэтому достаточно
    # выставить её до загрузки модели (значение, заданное снаружи, не перетираем).
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

    # ---- данные ----
    train_path = Path(cfg["data"]["train"])
    eval_path = Path(cfg["data"]["eval"])
    for p in (train_path, eval_path):
        if not p.exists():
            sys.exit(f"Нет датасета: {p}. Сначала прогнать generate_dataset.py и build_dataset.py.")

    train_records = [to_messages(r, system_prompt) for r in load_alpaca_jsonl(train_path)]
    eval_records = [to_messages(r, system_prompt) for r in load_alpaca_jsonl(eval_path)]
    if args.smoke:
        train_records = train_records[:64]  # дымовой тест — только подвыборка
    print(f"Данные: train={len(train_records)}, eval={len(eval_records)}")

    train_ds = Dataset.from_list(train_records)
    eval_ds = Dataset.from_list(eval_records) if eval_records else None

    # ---- модель в 4-bit NF4 ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print("Загружаю модель (4-bit NF4) ...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["path"],
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": gpu},
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- LoRA ----
    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
        bias="none",
    )

    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Параметров до LoRA (в 4-bit): {trainable_before:,}")

    # ---- аргументы обучения ----
    t = cfg["training"]
    batch_size = int(t.get("batch_size", 1))
    grad_accum = int(t.get("grad_accum", 8))
    epochs = float(t.get("epochs", 2))

    # trl 1.20 / transformers 5.x: warmup_ratio из SFTConfig убран (остался только warmup_steps),
    # поэтому долю разогрева из yaml переводим в шаги сами — на график lr это влияет так же.
    warmup_ratio = float(t.get("warmup_ratio", 0.03))
    total_steps = 40 if args.smoke else max(
        1, math.ceil(len(train_ds) / (batch_size * grad_accum) * epochs))
    warmup_steps = max(1, round(total_steps * warmup_ratio))

    sft_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        learning_rate=float(t.get("learning_rate", 2e-4)),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_steps=warmup_steps,
        weight_decay=float(t.get("weight_decay", 0.01)),
        seed=int(t.get("seed", 42)),
        logging_steps=int(t.get("logging_every", 5)),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_length,
        report_to="none",  # без внешних трекеров; логи — в run_info.json
    )
    if args.smoke:
        sft_kwargs.update(max_steps=40, eval_strategy="no", save_strategy="no",
                          load_best_model_at_end=False)
    elif eval_ds is not None:
        sft_kwargs.update(eval_strategy="epoch", save_strategy="epoch",
                          load_best_model_at_end=True, metric_for_best_model="eval_loss")
    else:
        sft_kwargs.update(eval_strategy="no", save_strategy="epoch",
                          load_best_model_at_end=False)

    sft_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainable_after = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"Параметров LoRA к обучению: {trainable_after:,} "
          f"({100.0 * trainable_after / trainable_before:.3f}% от-base)")

    # ---- обучение ----
    train_result = trainer.train(resume_from_checkpoint=args.resume_from)
    metrics = train_result.metrics

    print("\n=== Метрики обучения ===")
    for key in ("train_loss", "epoch", "train_runtime"):
        if key in metrics:
            print(f"  {key}: {metrics[key]}")

    # eval loss на holdout (не в smoke-режиме)
    if eval_ds is not None and not args.smoke:
        eval_metrics = trainer.evaluate()
        print(f"  eval_loss: {eval_metrics.get('eval_loss')}")
        metrics.update({k: v for k, v in eval_metrics.items() if k.startswith("eval_")})

    # ---- сохранение адаптера и отчёта о прогоне ----
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Адаптер сохранён: {adapter_dir}")

    run_info = {
        "config_file": str(Path(args.config).resolve()),
        "config": cfg,
        "smoke": args.smoke,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"torch": torch.__version__, "cuda": torch.version.cuda},
        "train_metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        "log_history_tail": trainer.state.log_history[-20:],
    }
    try:
        import transformers, peft as peft_mod, trl
        run_info["versions"].update({
            "transformers": transformers.__version__,
            "peft": peft_mod.__version__,
            "trl": trl.__version__,
        })
    except ImportError:
        pass
    (output_dir / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт о прогоне: {output_dir / 'run_info.json'}")


if __name__ == "__main__":
    main()
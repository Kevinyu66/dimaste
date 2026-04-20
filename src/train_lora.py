# train_lora_dimaste_qwen3_14b.py
# ======================================================
# Qwen2.5-14B-Instruct + LoRA (4bit)
# DimASTE Subtask 2 (Aspect + Opinion)
# Run: python train_lora_dimaste_qwen3_14b.py
# ======================================================


import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)



SYSTEM_MSG_MAP = {
    "eng": {
        "role": "system",
        "content": (
            "You are an information extraction system.\n"
            "Your task is to extract sentiment triplets (Aspect, Opinion, VA) from the given text.\n"
            "You must output exactly ONE JSON object and no extra text."
        )
    },

    "zho": {
        "role": "system",
        "content": (
            "你是一個資訊抽取系統。\n"
            "任務是從文本中抽取 (Aspect, Opinion, VA) 三元組。\n"
            "只能輸出唯一一個 JSON 物件，禁止多餘文字。"
        )
    },

    "jpn": {
        "role": "system",
        "content": (
            "あなたは情報抽出システムです。\n"
            "入力されたテキストから感情三つ組（Aspect, Opinion, VA）を抽出してください。\n"
            "出力は必ず「1つの JSON オブジェクト」のみとし、余分な説明は出力しないでください。"
        )
    },

    "rus": {
        "role": "system",
        "content": (
            "Вы — система извлечения информации.\n"
            "Ваша задача — извлечь сентиментные триплеты (Aspect, Opinion, VA) из текста.\n"
            "Вы должны вывести ровно ОДИН JSON-объект без лишнего текста."
        )
    },

    "ukr": {
        "role": "system",
        "content": (
            "Ви є системою вилучення інформації.\n"
            "Ваше завдання — витягнути сентиментні трійки (Aspect, Opinion, VA) з тексту.\n"
            "Ви повинні вивести рівно ОДИН JSON-об’єкт без зайвого тексту."
        )
    },

    "tat": {
        "role": "system",
        "content": (
            "Сез мәгълүмат чыгару системасы.\n"
            "Сезнең бурыч — тексттан сентимент өчлекләрне (Aspect, Opinion, VA) чыгару.\n"
            "Нәтиҗә бары тик БЕР JSON объект булырга тиеш, артык текст чыгарырга ярамый."
        )
    }
}

LANG = os.environ.get("LANG_CODE")

if LANG not in SYSTEM_MSG_MAP:
    raise ValueError(
        f"❌ Unsupported or missing LANG_CODE: {LANG}\n"
        f"Supported languages: {list(SYSTEM_MSG_MAP.keys())}"
    )

system_msg = SYSTEM_MSG_MAP[LANG]

# =========================
# 🔧 固定設定
# =========================


MODEL_NAME = "/workplace/Share/LLM_model/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"

TRAIN_FILE = os.environ["TRAIN_FILE"]
OUTPUT_DIR = os.environ["OUTPUT_DIR"]


# Sequence
MAX_LENGTH = 1024

# Training
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.03

# Precision / Memory
USE_4BIT = True
USE_BF16 = False
USE_FP16 = True

# Logging / Saving
LOGGING_STEPS = 10
SAVE_STEPS = 200
SAVE_TOTAL_LIMIT = 2

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# =========================
# Utils
# =========================

def preprocess(example, tokenizer, max_length=1024):
    user_msg = {
        "role": "user",
        "content": f"Text: {example['Text']}"
    }

    assistant_msg = {
        "role": "assistant",
        "content": json.dumps(
            {"Triplet": example["Triplet"]},
            ensure_ascii=False
        )
    }

    messages = [system_msg, user_msg, assistant_msg]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        max_length=max_length,
        truncation=True,
        return_tensors=None,   # 🔥 一定要 None
    )

    # 🔥 關鍵：明確取出 input_ids
    input_ids = encoded["input_ids"]

    return {
        "input_ids": input_ids,
        "labels": input_ids.copy(),
    }


# =========================
# Main
# =========================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("🔄 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    # Qwen3 沒有 pad_token 時補齊
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("🔄 Loading base model...")
    if USE_4BIT:
        from transformers import BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if USE_BF16 else torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            device_map={"": 0},      # 🔥 不用 auto，避免 offload
            quantization_config=bnb_cfg,
        )

        model = prepare_model_for_kbit_training(model)

    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            device_map={"": 0},
            torch_dtype=torch.bfloat16 if USE_BF16 else (
                torch.float16 if USE_FP16 else torch.float32
            ),
        )

    print("🔧 Applying LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("📂 Loading dataset...")
    dataset = load_dataset("json", data_files={"train": TRAIN_FILE})

    train_ds = dataset["train"].map(
        lambda x: preprocess(x, tokenizer, MAX_LENGTH),
        remove_columns=dataset["train"].column_names
    )

    from transformers import DataCollatorForSeq2Seq

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,  # 🔥 關鍵
    )

    print("🚀 Starting training...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        bf16=USE_BF16,
        fp16=USE_FP16,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=None,
        data_collator=collator,
        
    )

    trainer.train()

    print("💾 Saving LoRA adapter...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"✅ Training finished. Adapter saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    assert os.path.exists(TRAIN_FILE), f"{TRAIN_FILE} not found"
    main()

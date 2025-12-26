# train_t5_nmt.py

import os
import csv
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    TrainerCallback
)
from datasets import Dataset
import torch
from sacrebleu import corpus_bleu

# ==============================
# 配置
# ==============================

LOCAL_MODEL_PATH = "models/T5/original"
MODEL_NAME = "google-t5/t5-small"
DATA_DIR = "data/T5_Preprocess"
OUTPUT_DIR = "models/T5"
LOG_CSV_PATH = os.path.join(OUTPUT_DIR, "experiment_log.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LENGTH = 128
BATCH_SIZE = 256  # 显著提升
LEARNING_RATE = 5e-4 
EPOCHS = 50
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500

# ==============================
# 工具函数
# ==============================

class MetricsLoggingCallback(TrainerCallback):
    def __init__(self, log_path):
        self.log_path = log_path
        # 写入表头（仅一次）
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "eval_loss", "eval_bleu"])

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # metrics 包含 eval_loss, eval_bleu 等
        epoch = state.epoch
        # 获取最近的 train loss（从 log_history）
        train_loss = None
        for log in reversed(state.log_history):
            if "loss" in log:
                train_loss = log["loss"]
                break
        train_loss = train_loss or 0.0

        eval_loss = metrics.get("eval_loss", 0.0)
        eval_bleu = metrics.get("eval_bleu", metrics.get("eval_bleu_score", 0.0))  # 注意 key

        # 打印到控制台 ✅
        print(f"\n[Epoch {epoch:.2f}] Train Loss: {train_loss:.4f}, Eval Loss: {eval_loss:.4f}, BLEU: {eval_bleu:.2f}\n")

        # 写入 CSV
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, eval_loss, eval_bleu])

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f]

# ==============================
# 加载 tokenizer 和 model
# ==============================

tokenizer = T5Tokenizer.from_pretrained(
    LOCAL_MODEL_PATH, 
    legacy=False,
    local_files_only=True  # 强制仅从本地读取，不再尝试联网
)

model = T5ForConditionalGeneration.from_pretrained(
    LOCAL_MODEL_PATH,
    local_files_only=True  # 强制仅从本地读取
)

# ==============================
# 加载数据集
# ==============================

def load_split(split):
    src = load_txt(os.path.join(DATA_DIR, f"{split}.src"))
    tgt = load_txt(os.path.join(DATA_DIR, f"{split}.tgt"))
    raw_tgt = load_txt(os.path.join(DATA_DIR, f"{split}.tgt.raw"))  # 用于 BLEU reference
    return src, tgt, raw_tgt

train_src, train_tgt, _ = load_split("train")
valid_src, valid_tgt, valid_raw_tgt = load_split("valid")

train_dataset = Dataset.from_dict({"input": train_src, "target": train_tgt})
valid_dataset = Dataset.from_dict({"input": valid_src, "target": valid_tgt, "raw_target": valid_raw_tgt})

# def tokenize_fn(examples):
#     return tokenizer(
#         examples["input"],
#         text_target=examples["target"],
#         max_length=MAX_LENGTH,
#         truncation=True,
#         padding="max_length"
#     )

def tokenize_fn(examples):
    inputs = [ex.strip() for ex in examples["input"]]
    targets = [ex.strip() for ex in examples["target"]]
    
    # 一次性处理输入和输出
    model_inputs = tokenizer(
        inputs, 
        max_length=MAX_LENGTH, 
        truncation=True, 
        padding="max_length" # 如果用了 DataCollator，这里其实可以设为 False 进一步提速
    )
    
    labels = tokenizer(
        text_target=targets, 
        max_length=MAX_LENGTH, 
        truncation=True, 
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["input", "target"])
valid_dataset = valid_dataset.map(tokenize_fn, batched=True, remove_columns=["input", "target"])

# ==============================
# 自定义 compute_metrics（支持 BLEU）
# ==============================

# def compute_metrics(eval_pred):
#     preds, labels = eval_pred
#     if isinstance(preds, tuple):
#         preds = preds[0]

#     labels = torch.where(torch.tensor(labels) != -100, torch.tensor(labels), tokenizer.pad_token_id)

#     decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
#     decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

#     # ✅ 修正：每个 reference 单独成 list
#     references = [[label] for label in decoded_labels]
#     bleu = corpus_bleu(decoded_preds, references)
#     return {"bleu": bleu.score}

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]

    # 替换 -100
    import numpy as np
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    # 👈 安全性修复：防止 preds 出现越界 ID
    # 将超出 tokenizer 词表范围的 ID 强制截断为 pad_token_id
    preds = np.where((preds >= 0) & (preds < len(tokenizer)), preds, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [[label.strip()] for label in decoded_labels]

    bleu = corpus_bleu(decoded_preds, decoded_labels)
    return {"bleu": bleu.score}

# ==============================
# Trainer 配置
# ==============================

# training_args = Seq2SeqTrainingArguments(
#     output_dir=OUTPUT_DIR,
#     num_train_epochs=EPOCHS,
#     per_device_train_batch_size=BATCH_SIZE,
#     per_device_eval_batch_size=BATCH_SIZE,
#     eval_strategy="epoch",
#     save_strategy="epoch",
#     logging_steps=100,
#     learning_rate=LEARNING_RATE,
#     weight_decay=WEIGHT_DECAY,
#     warmup_steps=WARMUP_STEPS,
#     predict_with_generate=True,
#     generation_max_length=MAX_LENGTH,      # ✅ 新增
#     generation_num_beams=4,
#     fp16=False,
#     bf16=True,  # H100 必开
#     tf32=True,  # 进一步加速算术运算
#     load_best_model_at_end=True,
#     metric_for_best_model="bleu",
#     greater_is_better=True,
#     save_total_limit=3,
#     report_to="none",  # 不用 wandb
# )

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    warmup_steps=WARMUP_STEPS,
    predict_with_generate=True,
    generation_max_length=MAX_LENGTH,
    generation_num_beams=4,
    # --- 关键加速设置 ---
    bf16=True,           # H100 核心优化
    tf32=True,           # 核心加速
    dataloader_num_workers=8, 
    # ------------------
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    greater_is_better=True,
    save_total_limit=3,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    tokenizer=tokenizer,
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None # 提升张量计算效率
    ),
    compute_metrics=compute_metrics,
    callbacks=[
        MetricsLoggingCallback(LOG_CSV_PATH),
        EarlyStoppingCallback(early_stopping_patience=3)  # 👈 添加这行
    ],
)

# ==============================
# 开始训练
# ==============================

print("🚀 Starting T5 fine-tuning for Chinese→English translation...")
trainer.train()

# ==============================
# 最终保存（可选）
# ==============================

trainer.save_model(os.path.join(OUTPUT_DIR, "final"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))

print(f"✅ Training completed! Model and logs saved to: {OUTPUT_DIR}")
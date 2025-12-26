# t5_preprocess.py
# 专为 T5 微调设计的预处理脚本（中译英）

import os
import json
import re
from typing import List, Tuple

# ==============================
# 配置（与你的 preprocess.py 对齐）
# ==============================

DATA_CONFIG = {
    "train": ["data/train_100k.jsonl"],
    "valid": ["data/valid.jsonl"],
    "test":  ["data/test.jsonl"]
}

OUTPUT_DIR = "data/T5_Preprocess"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# T5 任务前缀（必须一致！）
TASK_PREFIX = "translate Chinese to English: "

# 最大长度（subword level，T5 默认 512，我们保守设 128）
MAX_LENGTH = 128

# 是否保存原始句子（用于 BLEU 计算）
SAVE_RAW_SENTENCES = True

# ==============================
# 工具函数
# ==============================

def clean_text(text: str) -> str:
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_dataset(file_list: List[str]) -> Tuple[List[str], List[str]]:
    src, tgt = [], []
    for file in file_list:
        if not os.path.exists(file):
            print(f"Warning: {file} not found, skipped.")
            continue
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    en = clean_text(item["en"])
                    zh = clean_text(item["zh"])
                    if en and zh:
                        src.append(zh)
                        tgt.append(en)
                except Exception as e:
                    print(f"Skip invalid line in {file}: {line[:100]}... Error: {e}")
    return src, tgt

# ==============================
# 主函数
# ==============================

def main():
    print("Preparing data for T5 fine-tuning (Chinese → English)...")

    for split_name, files in DATA_CONFIG.items():
        print(f"Processing split: {split_name}")
        src_raw, tgt_raw = load_dataset(files)
        
        src_t5 = []      # 带前缀的源句（用于 T5 input）
        tgt_t5 = []      # 目标语（用于 T5 output）
        src_saved = []   # 原始中文（用于 debug / reference）
        tgt_saved = []   # 原始英文（用于 BLEU）

        for zh, en in zip(src_raw, tgt_raw):
            # 构造 T5 输入格式
            t5_input = TASK_PREFIX + zh
            t5_target = en

            # 【可选】简单长度过滤（基于字符，非精确 subword）
            # 更精确的过滤可在训练时由 tokenizer 完成
            if len(t5_input) > 500 or len(t5_target) > 500:
                continue

            src_t5.append(t5_input)
            tgt_t5.append(t5_target)
            src_saved.append(zh)
            tgt_saved.append(en)

        # 保存带前缀的输入（纯文本，一行一句）
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.src"), "w", encoding="utf-8") as f:
            f.write("\n".join(src_t5))
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt"), "w", encoding="utf-8") as f:
            f.write("\n".join(tgt_t5))

        # 保存原始句子（用于 BLEU）
        if SAVE_RAW_SENTENCES:
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.src.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(src_saved))
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(tgt_saved))

        print(f"Saved {len(src_t5)} pairs for '{split_name}'.")

    print(f"\n✅ Preprocessing done! Output saved to: {OUTPUT_DIR}")
    print("\nNext steps:")
    print("1. Use these .src/.tgt files to create a Hugging Face Dataset")
    print("2. Tokenize with T5Tokenizer during training")
    print("3. Train with Seq2SeqTrainer")

if __name__ == "__main__":
    main()
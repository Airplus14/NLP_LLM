# ==============================
# 全局配置（请根据需要修改）
# ==============================

# 模式选择: "rnn" 或 "transformer"
# MODE = "rnn"  # 可选: "rnn", "transformer"
MODE = "transformer"

# 数据文件配置（支持多个训练集，如 train_10k, train_100k）
DATA_CONFIG = {
    "train": ["data/train_100k.jsonl"],  # 可添加多个，如 ["data/train_10k.jsonl", "data/train_100k.jsonl"]
    "valid": ["data/valid.jsonl"],
    "test":  ["data/test.jsonl"]
}

# 输出目录
OUTPUT_DIR = "data/RNN_Preprocess" if MODE == "rnn" else "data/Transformer_Preprocess"

# 长度限制
MAX_LENGTH_RNN = 50                # RNN 最大词数
MAX_LENGTH_TRANS = 128             # Transformer 最大 subword 数

# RNN 专用
MIN_FREQ = 3                       # 低频词过滤阈值

# Transformer 专用
VOCAB_SIZE = 32000                 # BPE 词表大小

# 是否保存原始句子（用于 debug）
SAVE_RAW_SENTENCES = True

# ==============================
# 以下为代码实现（无需修改）
# ==============================

import os
import json
import re
import jieba
import nltk
from collections import Counter
import sentencepiece as spm

nltk.download('punkt', quiet=True)
from nltk.tokenize import word_tokenize

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------
# 工具函数
# ------------------------------

def clean_text(text):
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def is_too_long(tokens, max_len):
    return len(tokens) == 0 or len(tokens) > max_len

def load_dataset(file_list):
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

# ------------------------------
# 主流程
# ------------------------------

def main():
    print("Step 1: Load all data to build unified vocabulary / tokenizer...")
    
    # 合并所有数据（train + valid + test）用于构建 tokenizer / vocab
    all_src, all_tgt = [], []
    for split in ["train", "valid", "test"]:
        src, tgt = load_dataset(DATA_CONFIG.get(split, []))
        all_src.extend(src)
        all_tgt.extend(tgt)
    
    print(f"Total sentences for vocab/BPE training: {len(all_src)}")

    if MODE == "rnn":
        process_rnn_mode(all_src, all_tgt)
    elif MODE == "transformer":
        process_transformer_mode()
    else:
        raise ValueError("MODE must be 'rnn' or 'transformer'")

# ------------------------------
# RNN 模式：统一词表 + 分别保存各 split
# ------------------------------

def process_rnn_mode(all_src, all_tgt):
    print("Building RNN word-level tokenization and vocabulary...")

    # 对全部数据分词以构建词表
    all_src_toks = [list(jieba.cut(s)) for s in all_src]
    all_tgt_toks = [word_tokenize(t.lower()) for t in all_tgt]

    # 构建词表（含低频过滤）
    def build_vocab(tokens_list, min_freq):
        counter = Counter()
        for toks in tokens_list:
            counter.update(toks)
        vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>'] + \
                [w for w, c in counter.items() if c >= min_freq]
        return vocab, {w: i for i, w in enumerate(vocab)}
    
    src_vocab, src_w2i = build_vocab(all_src_toks, MIN_FREQ)
    tgt_vocab, tgt_w2i = build_vocab(all_tgt_toks, MIN_FREQ)

    # 保存词表
    with open(os.path.join(OUTPUT_DIR, "src.vocab"), "w", encoding="utf-8") as f:
        f.write("\n".join(src_vocab))
    with open(os.path.join(OUTPUT_DIR, "tgt.vocab"), "w", encoding="utf-8") as f:
        f.write("\n".join(tgt_vocab))

    print(f"Source vocab size: {len(src_vocab)}, Target vocab size: {len(tgt_vocab)}")

    # 处理每个 split
    for split_name, files in DATA_CONFIG.items():
        src_raw, tgt_raw = load_dataset(files)
        src_out, tgt_out = [], []
        src_raw_saved, tgt_raw_saved = [], []

        for zh, en in zip(src_raw, tgt_raw):
            s_toks = list(jieba.cut(zh))
            t_toks = word_tokenize(en.lower())
            if not is_too_long(s_toks, MAX_LENGTH_RNN - 2) and not is_too_long(t_toks, MAX_LENGTH_RNN - 2):
                # 加上 <SOS> 和 <EOS>
                src_line = ["<SOS>"] + s_toks + ["<EOS>"]
                tgt_line = ["<SOS>"] + t_toks + ["<EOS>"]
                src_out.append(" ".join(src_line))
                tgt_out.append(" ".join(tgt_line))
                src_raw_saved.append(zh)
                tgt_raw_saved.append(en)

        # 保存 tokenized
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.src"), "w", encoding="utf-8") as f:
            f.write("\n".join(src_out))
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt"), "w", encoding="utf-8") as f:
            f.write("\n".join(tgt_out))

        # 保存原始句子（可选）
        if SAVE_RAW_SENTENCES:
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.src.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(src_raw_saved))
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(tgt_raw_saved))

        print(f"Saved {len(src_out)} pairs for '{split_name}'.")

# ------------------------------
# Transformer 模式：严格 BPE 流程
# ------------------------------

def process_transformer_mode():
    print("Step 1: Training SentencePiece BPE tokenizer using ONLY training data...")

    # 1. 仅加载训练集数据用于训练 BPE (学术规范：防止 Leakage)
    src_train, tgt_train = load_dataset(DATA_CONFIG.get("train", []))
    
    combined_train_path = os.path.join(OUTPUT_DIR, "train_for_bpe.txt")
    with open(combined_train_path, "w", encoding="utf-8") as f:
        for s, t in zip(src_train, tgt_train):
            f.write(s + "\n")
            f.write(t + "\n")

    # 2. 训练 BPE 模型
    model_prefix = os.path.join(OUTPUT_DIR, "spm")
    spm.SentencePieceTrainer.train(
        input=combined_train_path,
        model_prefix=model_prefix,
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=1.0,
        num_threads=16,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<PAD>",
        unk_piece="<UNK>",
        bos_piece="<SOS>",
        eos_piece="<EOS>",
        # 【关键修复】从这里移除 <SOS>, <EOS>, <PAD>, <UNK>
        # 如果你没有其他特殊符号（如 [MASK]），可以直接传空列表或删掉这一行
        user_defined_symbols=[] 
    )

    # 3. 加载训练好的 tokenizer
    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
    print(f"SentencePiece vocabulary trained. Size: {sp.get_piece_size()}")

    # 4. 导出词表文本文件 (方便模型初始化使用)
    vocab_path = os.path.join(OUTPUT_DIR, "transformer.vocab")
    with open(vocab_path, "w", encoding="utf-8") as f:
        for i in range(sp.get_piece_size()):
            f.write(f"{sp.id_to_piece(i)}\n")

    # 5. 处理每个 split (train, valid, test)
    for split_name, files in DATA_CONFIG.items():
        src_raw, tgt_raw = load_dataset(files)
        src_bpe, tgt_bpe = [], []
        src_raw_saved, tgt_raw_saved = [], []

        print(f"Processing '{split_name}' split...")
        for zh, en in zip(src_raw, tgt_raw):
            # 【✅ 修正：使用 add_bos=True / add_eos=True 自动添加控制符号】
            s_ids = sp.encode(zh, add_bos=True, add_eos=True)
            t_ids = sp.encode(en, add_bos=True, add_eos=True)

            # 转为字符串形式（使用 SentencePiece 的标准表示：<s>, </s>）
            s_pieces = [sp.id_to_piece(i) for i in s_ids]
            t_pieces = [sp.id_to_piece(i) for i in t_ids]

            # 长度过滤
            if len(s_pieces) <= MAX_LENGTH_TRANS and len(t_pieces) <= MAX_LENGTH_TRANS:
                src_bpe.append(" ".join(s_pieces))
                tgt_bpe.append(" ".join(t_pieces))
                src_raw_saved.append(zh)
                tgt_raw_saved.append(en)

        # 6. 保存 BPE Tokenized 结果
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.src"), "w", encoding="utf-8") as f:
            f.write("\n".join(src_bpe))
        with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt"), "w", encoding="utf-8") as f:
            f.write("\n".join(tgt_bpe))

        # 7. 保存原始句子以便后续计算 BLEU (对比用)
        if SAVE_RAW_SENTENCES:
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.src.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(src_raw_saved))
            with open(os.path.join(OUTPUT_DIR, f"{split_name}.tgt.raw"), "w", encoding="utf-8") as f:
                f.write("\n".join(tgt_raw_saved))

        print(f"Split '{split_name}' done. Saved {len(src_bpe)} pairs.")

# ------------------------------

if __name__ == "__main__":
    main()
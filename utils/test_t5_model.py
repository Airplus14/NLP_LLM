# test_t5_model.py
import os
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from datasets import Dataset
from sacrebleu import corpus_bleu
import csv

# ==============================
# 配置（与 train_t5_nmt.py 保持一致）
# ==============================
MODEL_NAME = "google-t5/t5-small"
DATA_DIR = "data/T5_Preprocess"
OUTPUT_DIR = "models/T5"
LOCAL_MODEL_PATH = "models/T5/original"

# 测试集路径
TEST_SRC_PATH = os.path.join(DATA_DIR, "test.src")
TEST_TGT_PATH = os.path.join(DATA_DIR, "test.tgt")  # 真实参考译文（用于 BLEU）

# 模型路径（可选：final / checkpoint-xxx）
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "final")  # 可改为 "checkpoint-28125" 等
MAX_LENGTH = 128

# ==============================
# 工具函数
# ==============================

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f]

def load_test_data():
    src_lines = load_txt(TEST_SRC_PATH)
    tgt_lines = load_txt(TEST_TGT_PATH)
    return src_lines, tgt_lines

# ==============================
# 主评估函数
# ==============================
@torch.no_grad()
def evaluate_t5_model(checkpoint_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    # 加载 tokenizer 和 model
    tokenizer = T5Tokenizer.from_pretrained(
        LOCAL_MODEL_PATH, 
        legacy=False,
        local_files_only=True  # 强制仅从本地读取，不再尝试联网
    )
    model = T5ForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        from_tf=False,
        local_files_only=True  # 强制仅从本地读取
    )
    model.to(device)
    model.eval()

    # 加载测试数据
    src_sentences, ref_sentences = load_test_data()
    print(f"📊 测试集大小: {len(src_sentences)}")

    # 构造输入格式：t5 要求 "translate Chinese to English: xxx"
    inputs = ["translate Chinese to English: " + sent for sent in src_sentences]
    inputs_ids = tokenizer(inputs, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)

    # 批量生成翻译（使用 generate）
    outputs = model.generate(
        **inputs_ids,
        max_length=MAX_LENGTH,
        num_beams=5,
        early_stopping=True,
        do_sample=False,
        temperature=1.0
    )

    # 解码生成结果
    generated_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    # 计算 BLEU
    # 注意：sacrebleu 需要 [[ref1], [ref2], ...] 的结构
    references = [[ref] for ref in ref_sentences]
    bleu_score = corpus_bleu(generated_texts, references)

    # 打印结果
    print(f"\n✅ BLEU Score: {bleu_score.score:.2f}")
    print(f"BLEU details: {bleu_score}")

    # 输出前 5 条示例
    print("\n📝 前 3 条生成结果:")
    for i in range(min(3, len(src_sentences))):
        print(f"{i+1}. Input: {src_sentences[i]}")
        print(f"   Output: {generated_texts[i]}")
        print(f"   Reference: {ref_sentences[i]}")
        print("-" * 60)

    # 可选：保存结果到文件
    save_results_to_csv(generated_texts, ref_sentences, checkpoint_dir)

    print(f"\n✅ 评估完成！结果已保存至 'results_t5.csv'")

def save_results_to_csv(preds, refs, checkpoint_dir):
    filename = "results_t5.csv"
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "prediction", "reference"])
        for pred, ref in zip(preds, refs):
            writer.writerow([pred.split("translate Chinese to English: ", 1)[-1], pred, ref])

# ==============================
# 运行主程序
# ==============================
if __name__ == "__main__":
    # 你可以选择不同的 checkpoint
    checkpoint_path = "models/T5/final"  # 若为 None，则加载 final 模型
    # checkpoint_path = os.path.join(OUTPUT_DIR, "checkpoint-28125")  # 可选

    evaluate_t5_model('models/T5/checkpoint-2737')
    evaluate_t5_model('models/T5/checkpoint-3519')
    evaluate_t5_model('models/T5/checkpoint-3910')
    evaluate_t5_model(checkpoint_path)
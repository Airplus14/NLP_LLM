from transformers import T5ForConditionalGeneration, T5Tokenizer

MODEL_NAME = "google-t5/t5-small"
SAVE_PATH = "models/T5/original" # 你想保存的本地路径

# 下载并保存
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME, legacy=False)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

tokenizer.save_pretrained(SAVE_PATH)
model.save_pretrained(SAVE_PATH)

print(f"已成功保存模型和分词器到: {SAVE_PATH}")
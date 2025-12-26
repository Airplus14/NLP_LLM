import os
import math
import torch
import torch.nn as nn
import sentencepiece as spm
from tqdm import tqdm

# ======================
# 配置（与训练时完全一致）
# ======================
D_MODEL = 512
N_HEAD = 8
NUM_LAYERS = 6
DROP_OUT = 0.1
MAX_SEQ_LEN = 512
BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data/Transformer_Preprocess")
SPM_MODEL_PATH = os.path.join(DATA_DIR, "spm.model")
MODEL_BASE_DIR = os.path.join(BASE_DIR, "models/Transformer_v2")

# ======================
# 模型组件（必须与训练时一致）
# ======================
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=MAX_SEQ_LEN):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
    def forward(self, x):
        positions = torch.arange(0, x.size(1), device=x.device).unsqueeze(0)
        return x + self.pe(positions)

class TransformerNMT(nn.Module):
    def __init__(self, vocab_size, norm_type="LayerNorm", pos_type="absolute"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)

        if pos_type == "absolute":
            self.pos_encoder = PositionalEncoding(D_MODEL)
        else:
            self.pos_encoder = LearnedPositionalEncoding(D_MODEL)

        def get_norm():
            return nn.LayerNorm(D_MODEL) if norm_type == "LayerNorm" else RMSNorm(D_MODEL)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=2048,
            dropout=DROP_OUT, batch_first=True, activation='relu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS, norm=get_norm())

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=2048,
            dropout=DROP_OUT, batch_first=True, activation='relu'
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=NUM_LAYERS, norm=get_norm())

        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, src, tgt, src_padding_mask=None, tgt_padding_mask=None, tgt_mask=None):
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(D_MODEL))
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(D_MODEL))
        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=tgt_padding_mask,
                           memory_key_padding_mask=src_padding_mask)
        return self.fc_out(out)

# ======================
# 数据加载（只用于读取测试集原文）
# ======================
def load_test_sentences():
    with open(os.path.join(DATA_DIR, "test.src"), encoding='utf-8') as f:
        src_lines = [line.strip() for line in f.readlines()]
    with open(os.path.join(DATA_DIR, "test.tgt"), encoding='utf-8') as f:
        tgt_lines = [line.strip() for line in f.readlines()]
    return src_lines, tgt_lines

# ======================
# 主推理函数
# ======================
@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL_PATH)
    vocab_size = sp.get_piece_size()

    # 加载模型
    model = TransformerNMT(vocab_size=vocab_size, norm_type="RMSNorm", pos_type="learned")
    ckpt_path = os.path.join(MODEL_BASE_DIR, "Norm_RMSNorm_Pos_learned_best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    PAD, BOS, EOS = sp.pad_id(), sp.bos_id(), sp.eos_id()

    # 读取原始句子（用于显示 input）
    src_sentences, tgt_sentences = load_test_sentences()

    print(f"✅ 模型已加载。设备：{device}")
    print("="*60)

    # 遍历测试集（你可以限制数量，比如前20条）
    for idx in tqdm(range(len(src_sentences)), desc="Generating outputs"):
        # 原始输入句子（人类可读）
        raw_input = src_sentences[idx]

        # 分词为 ID
        src_pieces = raw_input.split()
        src_ids = [sp.piece_to_id(p) for p in src_pieces]
        src_tensor = torch.tensor([src_ids], device=device)  # [1, L]

        # 自回归生成
        generated = [BOS]
        for _ in range(128):
            tgt_tensor = torch.tensor([generated], device=device)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tensor.size(1), device=device)
            out = model(
                src_tensor,
                tgt_tensor,
                src_padding_mask=(src_tensor == PAD),
                tgt_padding_mask=(tgt_tensor == PAD),
                tgt_mask=tgt_mask
            )
            next_token = out[0, -1].argmax().item()
            generated.append(next_token)
            if next_token == EOS:
                break

        # 移除特殊符号后解码
        clean_gen = [x for x in generated if x not in (BOS, EOS, PAD)]
        output_text = sp.decode(clean_gen)

        # 打印格式
        print(f"index：{idx}")
        print(f"input：{raw_input}")
        print(f"output：{output_text}")
        print("-" * 60)

if __name__ == "__main__":
    main()
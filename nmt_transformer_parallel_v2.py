import os
import math
import csv
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
from sacrebleu.metrics.bleu import BLEU
from tqdm import tqdm

torch.set_float32_matmul_precision("high")

# ======================
# 配置与超参数
# ======================
EPOCHS = 50
MICRO_BATCH = 256        # 每个 DataLoader batch
EFFECTIVE_BATCH = 512    # 大 batch
ACCUM_STEPS = EFFECTIVE_BATCH // MICRO_BATCH
LEARNING_RATE = 1.0      # 注意：使用 scale=1.0，实际 lr 由 scheduler 控制
D_MODEL = 512
N_HEAD = 8
NUM_LAYERS = 6
DROP_OUT = 0.1
MAX_SEQ_LEN = 512
WARMUP_STEPS = 4000      # 标准 Transformer warmup steps

BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data/Transformer_Preprocess")
SPM_MODEL_PATH = os.path.join(DATA_DIR, "spm.model")
MODEL_BASE_DIR = os.path.join(BASE_DIR, "models/Transformer")
os.makedirs(MODEL_BASE_DIR, exist_ok=True)

# ======================
# 1. 模型组件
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
# 2. 数据加载
# ======================
class NMTDataset(Dataset):
    def __init__(self, split):
        self.src_data = open(f"{DATA_DIR}/{split}.src", encoding='utf-8').readlines()
        self.tgt_data = open(f"{DATA_DIR}/{split}.tgt", encoding='utf-8').readlines()
        self.sp = spm.SentencePieceProcessor(model_file=SPM_MODEL_PATH)
    def __len__(self): 
        return len(self.src_data)
    def __getitem__(self, idx):
        src_ids = [self.sp.piece_to_id(p) for p in self.src_data[idx].strip().split()]
        tgt_ids = [self.sp.piece_to_id(p) for p in self.tgt_data[idx].strip().split()]
        return torch.tensor(src_ids), torch.tensor(tgt_ids)

def collate_fn(batch):
    src_list, tgt_list = zip(*batch)
    src_pad = nn.utils.rnn.pad_sequence(src_list, batch_first=True, padding_value=0)
    tgt_pad = nn.utils.rnn.pad_sequence(tgt_list, batch_first=True, padding_value=0)
    return src_pad, tgt_pad

# ======================
# 3. 推理 / BLEU
# ======================
@torch.no_grad()
def run_inference(model, dataset, sp, device, limit=300):
    model.eval()
    bleu = BLEU()
    PAD, BOS, EOS = sp.pad_id(), sp.bos_id(), sp.eos_id()
    refs, hyps = [], []

    def clean_ids(ids):
        return [x for x in ids if x not in (BOS, EOS, PAD)]

    for i in tqdm(range(min(limit, len(dataset))), leave=False):
        src, tgt = dataset[i]
        src = src.unsqueeze(0).to(device)
        generated = [BOS]

        for _ in range(128):
            tgt_tensor = torch.tensor([generated], device=device)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tensor.size(1), device=device)
            out = model(src, tgt_tensor,
                        src_padding_mask=(src == PAD),
                        tgt_padding_mask=(tgt_tensor == PAD),
                        tgt_mask=tgt_mask)
            next_token = out[0, -1].argmax().item()
            generated.append(next_token)
            if next_token == EOS:
                break

        # ✅ 关键：移除 BOS/EOS/PAD 后再 decode
        hyps.append(sp.decode(clean_ids(generated)))
        refs.append([sp.decode(clean_ids(tgt.tolist()))])

    return bleu.corpus_score(hyps, refs).score

# ======================
# 4. Worker：单 GPU 训练
# ======================
def worker(gpu_id, tasks):
    device = torch.device(f"cuda:{gpu_id}")
    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL_PATH)
    train_dataset = NMTDataset("train")
    train_loader = DataLoader(train_dataset, batch_size=MICRO_BATCH,
                              shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_dataset = NMTDataset("valid")
    test_dataset = NMTDataset("test")

    for norm_type, pos_type in tasks:
        exp_name = f"Norm_{norm_type}_Pos_{pos_type}"
        log_path = os.path.join(MODEL_BASE_DIR, f"log_gpu{gpu_id}_{exp_name}.csv")
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "valid_bleu", "lr"])

        model = TransformerNMT(vocab_size=32000, norm_type=norm_type, pos_type=pos_type).to(device)
        # 注意：初始 lr 设为 1.0，实际由 scheduler 缩放
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)

        criterion = nn.CrossEntropyLoss(ignore_index=sp.pad_id(), label_smoothing=0.1)

        # ✅ 使用 Inverse Square Root Scheduler（带 warmup）
        def lr_lambda(step):
            if step == 0:
                step = 1  # avoid zero division
            return D_MODEL ** -0.5 * min(step ** -0.5, step * WARMUP_STEPS ** -1.5)

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        scaler = torch.amp.GradScaler()
        best_bleu = 0.0
        global_step = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            accum_steps_in_epoch = 0

            for src, tgt in train_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_input, tgt_out = tgt[:, :-1], tgt[:, 1:]
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_input.size(1), device=device)
                # ✅ 使用 float mask（PyTorch 默认）

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(src, tgt_input,
                                   src_padding_mask=(src == sp.pad_id()),
                                   tgt_padding_mask=(tgt_input == sp.pad_id()),
                                   tgt_mask=tgt_mask)
                    loss = criterion(output.reshape(-1, output.size(-1)), tgt_out.reshape(-1))
                    loss = loss / ACCUM_STEPS

                scaler.scale(loss).backward()

                if (accum_steps_in_epoch + 1) % ACCUM_STEPS == 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()  # ✅ 每 effective step 更新一次 lr
                    global_step += 1

                total_loss += loss.item() * ACCUM_STEPS
                accum_steps_in_epoch += 1

            # 处理剩余梯度（如果 batch 不整除）
            if accum_steps_in_epoch % ACCUM_STEPS != 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            avg_loss = total_loss / len(train_loader)
            val_bleu = run_inference(model, valid_dataset, sp, device)
            current_lr = optimizer.param_groups[0]["lr"]

            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, f"{avg_loss:.4f}", f"{val_bleu:.2f}", f"{current_lr:.8f}"])
            print(f"GPU {gpu_id} | {exp_name} | Epoch {epoch} | Loss {avg_loss:.4f} | BLEU {val_bleu:.2f} | LR {current_lr:.8f}")

            if val_bleu > best_bleu:
                best_bleu = val_bleu
                torch.save(model.state_dict(), os.path.join(MODEL_BASE_DIR, f"{exp_name}_best.pt"))

        # 测试集 BLEU
        test_bleu = run_inference(model, test_dataset, sp, device, limit=1000)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(["FINAL_TEST", "-", "-", f"{test_bleu:.2f}"])
        print(f"✅ GPU {gpu_id} | {exp_name} Test BLEU: {test_bleu:.2f}")
        del model
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

# ======================
# 5. 多 GPU 主入口
# ======================
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    norms = ["LayerNorm", "RMSNorm"]
    positions = ["absolute", "learned"]  # 更准确命名（原 "relative" 易误解）
    tasks = list(itertools.product(norms, positions))
    num_gpus = min(4, torch.cuda.device_count())
    processes = []

    for i in range(num_gpus):
        p = mp.Process(target=worker, args=(i, tasks[i::num_gpus]))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

    # 合并日志
    import pandas as pd
    all_rows = []
    for gpu_id in range(num_gpus):
        gpu_tasks = tasks[gpu_id::num_gpus]
        for norm_type, pos_type in gpu_tasks:
            path = os.path.join(MODEL_BASE_DIR, f"log_gpu{gpu_id}_Norm_{norm_type}_Pos_{pos_type}.csv")
            if os.path.exists(path):
                df = pd.read_csv(path)
                df["exp_name"] = f"Norm_{norm_type}_Pos_{pos_type}"
                all_rows.append(df)

    if all_rows:
        final_df = pd.concat(all_rows, ignore_index=True)
        cols = ["exp_name"] + [c for c in final_df.columns if c != "exp_name"]
        final_df = final_df[cols]
        final_df.to_csv(os.path.join(MODEL_BASE_DIR, "experiment_log.csv"), index=False)
        print("✨ 全部完成！结果已保存 experiment_log.csv")
    else:
        print("❌ 没有找到任何日志文件，合并失败")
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
# 配置与超参数（基础值，会被覆盖）
# ======================
EPOCHS = 50
MICRO_BATCH = 128        # 固定 micro batch，避免 OOM
BASE_LR_SCALE = 1.0      # 基础 scale，实际 lr = scale * (d_model^-0.5 * min(...))
WARMUP_STEPS = 4000
MAX_SEQ_LEN = 512
DROP_OUT = 0.1
BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data/Transformer_Preprocess")
SPM_MODEL_PATH = os.path.join(DATA_DIR, "spm.model")
MODEL_BASE_DIR = os.path.join(BASE_DIR, "models/Transformer_Ablation")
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
# 修改模型定义：支持传入 d_model / num_layers
# ======================
class TransformerNMT(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, norm_type="RMSNorm", pos_type="learned"):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

        if pos_type == "absolute":
            self.pos_encoder = PositionalEncoding(d_model)
        else:
            self.pos_encoder = LearnedPositionalEncoding(d_model, max_len=MAX_SEQ_LEN)

        def get_norm():
            return nn.LayerNorm(d_model) if norm_type == "LayerNorm" else RMSNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=d_model // 64, dim_feedforward=4 * d_model,
            dropout=DROP_OUT, batch_first=True, activation='relu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, norm=get_norm())

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=d_model // 64, dim_feedforward=4 * d_model,
            dropout=DROP_OUT, batch_first=True, activation='relu'
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers, norm=get_norm())

        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_padding_mask=None, tgt_padding_mask=None, tgt_mask=None):
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=tgt_padding_mask,
                           memory_key_padding_mask=src_padding_mask)
        return self.fc_out(out)
    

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

    # for i in tqdm(range(min(limit, len(dataset))), leave=False):
    for i in range(min(limit, len(dataset))):
        src, tgt = dataset[i]
        src = src.unsqueeze(0).to(device)
        generated = [BOS]

        for _ in range(128):
            tgt_tensor = torch.tensor([generated], device=device)
            # tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tensor.size(1), device=device)
            L = tgt_tensor.size(1)
            tgt_mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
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
# Worker：单 GPU 训练（超参版本）
# ======================
def worker(gpu_id, tasks):
    device = torch.device(f"cuda:{gpu_id}")
    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL_PATH)
    PAD_ID = sp.pad_id()
    train_dataset = NMTDataset("train")
    valid_dataset = NMTDataset("valid")
    test_dataset = NMTDataset("test")

    for config in tasks:
        eff_batch, lr_scale, d_model, num_layers = config
        accum_steps = eff_batch // MICRO_BATCH

        exp_name = f"BS{eff_batch}_LRx{lr_scale}_DM{d_model}_L{num_layers}"
        log_path = os.path.join(MODEL_BASE_DIR, f"log_gpu{gpu_id}_{exp_name}.csv")
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "valid_bleu", "lr"])

        print(f"GPU {gpu_id} starting: {exp_name}")

        # DataLoader（注意 shuffle 和 num_workers）
        train_loader = DataLoader(train_dataset, batch_size=MICRO_BATCH,
                                  shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)

        model = TransformerNMT(
            vocab_size=32000,
            d_model=d_model,
            num_layers=num_layers,
            norm_type="RMSNorm",
            pos_type="learned"
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.1)

        # ✅ 带 scale 的 inverse sqrt scheduler
        def lr_lambda(step):
            if step == 0:
                step = 1
            base_lr = (d_model ** -0.5) * min(step ** -0.5, step * (WARMUP_STEPS ** -1.5))
            return base_lr * lr_scale

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler()
        best_bleu = 0.0
        global_step = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            step_count = 0

            # for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            for src, tgt in train_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_input, tgt_out = tgt[:, :-1], tgt[:, 1:]
                # tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_input.size(1), device=device)
                T = tgt_input.size(1)
                tgt_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(
                        src, tgt_input,
                        src_padding_mask=(src == PAD_ID),
                        tgt_padding_mask=(tgt_input == PAD_ID),
                        tgt_mask=tgt_mask
                    )
                    loss = criterion(output.reshape(-1, output.size(-1)), tgt_out.reshape(-1))
                    loss = loss / accum_steps

                scaler.scale(loss).backward()

                if (step_count + 1) % accum_steps == 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1

                total_loss += loss.item() * accum_steps
                step_count += 1

            # 处理尾部梯度（非整除情况）
            if step_count % accum_steps != 0:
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

        # Test
        test_bleu = run_inference(model, test_dataset, sp, device, limit=1000)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(["FINAL_TEST", "-", "-", f"{test_bleu:.2f}"])
        print(f"✅ GPU {gpu_id} | {exp_name} Test BLEU: {test_bleu:.2f}")

        del model
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

# ======================
# 主入口：定义 8 种超参组合，分配到 4 卡
# ======================
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)

    # 超参网格
    batch_sizes = [512, 1024]
    lr_scales = [1.0, 2.0]
    model_scales = [
        (256, 4),   # small
        (512, 6),   # base
    ]

    tasks = []
    for bs in batch_sizes:
        for lr in lr_scales:
            for (d_model, n_layer) in model_scales:
                tasks.append((bs, lr, d_model, n_layer))

    assert len(tasks) == 8, "Should be 8 combinations"

    num_gpus = min(4, torch.cuda.device_count())
    processes = []

    for i in range(num_gpus):
        gpu_tasks = tasks[i::num_gpus]  # 每卡分 2 个任务
        p = mp.Process(target=worker, args=(i, gpu_tasks))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # 合并日志
    import pandas as pd
    all_rows = []
    for gpu_id in range(num_gpus):
        gpu_tasks = tasks[gpu_id::num_gpus]
        for (bs, lr, d_model, n_layer) in gpu_tasks:
            exp_name = f"BS{bs}_LRx{lr}_DM{d_model}_L{n_layer}"
            path = os.path.join(MODEL_BASE_DIR, f"log_gpu{gpu_id}_{exp_name}.csv")
            if os.path.exists(path):
                df = pd.read_csv(path)
                df["exp_name"] = exp_name
                all_rows.append(df)

    if all_rows:
        final_df = pd.concat(all_rows, ignore_index=True)
        cols = ["exp_name"] + [c for c in final_df.columns if c != "exp_name"]
        final_df = final_df[cols]
        final_df.to_csv(os.path.join(MODEL_BASE_DIR, "hyperparam_ablation_log.csv"), index=False)
        print("✨ 超参消融实验完成！结果已保存至 hyperparam_ablation_log.csv")
    else:
        print("❌ 未找到任何日志文件")
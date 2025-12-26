import os
import time
import random
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from tqdm import tqdm

# =====================
# 基础配置与超参
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "RNN_Preprocess")
MODEL_DIR = os.path.join(BASE_DIR, "models", "RNN_Parallel")
os.makedirs(MODEL_DIR, exist_ok=True)

SEED = 42
EMBED = 256
HIDDEN = 512
LAYERS = 2
DROPOUT = 0.3
BATCH = 256
EPOCHS = 30
LR = 2e-3
CLIP = 1.0
MAX_LEN = 50
BEAM_SIZE = 4

# =====================
# 数据组件
# =====================

class Vocab:
    def __init__(self, path):
        self.token2idx = {}
        self.idx2token = []
        with open(path, encoding="utf-8") as f:
            for i, tok in enumerate(f):
                tok = tok.strip()
                self.token2idx[tok] = i
                self.idx2token.append(tok)
        self.pad = self.token2idx.get("<PAD>", 0)
        self.sos = self.token2idx.get("<SOS>", 2)
        self.eos = self.token2idx.get("<EOS>", 3)

class NMTDataset(Dataset):
    def __init__(self, src, tgt, sv, tv):
        self.sv, self.tv = sv, tv
        self.src = [l.split() for l in open(src, encoding="utf-8")]
        self.tgt = [l.split() for l in open(tgt, encoding="utf-8")]
    def __len__(self): return len(self.src)
    def __getitem__(self, i):
        s = [self.sv.token2idx.get(w, 0) for w in self.src[i]]
        t = [self.tv.token2idx.get(w, 0) for w in self.tgt[i]]
        return torch.tensor(s), torch.tensor(t)

def collate(batch):
    s, t = zip(*batch)
    s = nn.utils.rnn.pad_sequence(s, batch_first=True, padding_value=0)
    t = nn.utils.rnn.pad_sequence(t, batch_first=True, padding_value=0)
    return s, t

# =====================
# 模型组件
# =====================

class Encoder(nn.Module):
    def __init__(self, vocab, rnn_type):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMBED, padding_idx=0)
        R = nn.GRU if rnn_type == "GRU" else nn.LSTM
        self.rnn = R(EMBED, HIDDEN, LAYERS, batch_first=True, dropout=DROPOUT if LAYERS > 1 else 0.0)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1).to('cpu')
        emb = self.emb(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        enc_packed, hid = self.rnn(packed)
        enc, _ = nn.utils.rnn.pad_packed_sequence(enc_packed, batch_first=True, total_length=x.size(1))
        return enc, hid

class Attention(nn.Module):
    def __init__(self, attn_type):
        super().__init__()
        self.attn_type = attn_type
        if attn_type == "additive":
            self.W = nn.Linear(HIDDEN, HIDDEN)
            self.U = nn.Linear(HIDDEN, HIDDEN)
            self.v = nn.Linear(HIDDEN, 1)
        elif attn_type == "multiplicative":
            self.W = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, h, enc, mask):
        if self.attn_type == "dot":
            s = torch.bmm(h.unsqueeze(1), enc.transpose(1, 2))
        elif self.attn_type == "multiplicative":
            s = torch.bmm(self.W(h).unsqueeze(1), enc.transpose(1, 2))
        else: # additive
            h_expand = h.unsqueeze(1).expand_as(enc)
            s = self.v(torch.tanh(self.W(h_expand) + self.U(enc))).transpose(1, 2)
        
        s = s.masked_fill(~mask.unsqueeze(1), -1e4) # 适配半精度，不使用 -1e9
        a = torch.softmax(s, dim=-1)
        ctx = torch.bmm(a, enc).squeeze(1)
        return ctx, a.squeeze(1)

class Decoder(nn.Module):
    def __init__(self, vocab, rnn_type, attn_type):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMBED, padding_idx=0)
        self.emb_drop = nn.Dropout(DROPOUT)
        R = nn.GRU if rnn_type == "GRU" else nn.LSTM
        # 输入是 Embedding + Hidden (来自 Context)
        self.rnn = R(EMBED + HIDDEN, HIDDEN, LAYERS, batch_first=True, dropout=DROPOUT if LAYERS > 1 else 0.0)
        self.attn = Attention(attn_type)
        # 注意这里是 HIDDEN * 2，因为我们要拼接 RNN 输出和 Context
        self.fc = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN), 
            nn.Tanh(), 
            nn.Linear(HIDDEN, vocab)
        )

    def forward(self, x, enc, hid, mask):
        emb = self.emb_drop(self.emb(x)) # [B, 1, E]
        
        # 1. 用上一步隐藏状态算当前的 Attention
        h_t = hid[0][-1] if isinstance(hid, tuple) else hid[-1]
        ctx, attn = self.attn(h_t, enc, mask) # [B, H]
        
        # 2. 拼接输入到 RNN
        rnn_in = torch.cat([emb, ctx.unsqueeze(1)], dim=-1)
        out, hid = self.rnn(rnn_in, hid) # out: [B, 1, H]
        
        # 3. 拼接 RNN 输出和 Context 向量送入全连接层
        combined = torch.cat([out.squeeze(1), ctx], dim=-1) # [B, H*2]
        logits = self.fc(combined)
        
        return logits, hid, attn

class Seq2Seq(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.enc, self.dec = enc, dec
    def forward(self, src, tgt, tf_ratio=1.0):
        enc, hid = self.enc(src)
        mask = src != 0
        outputs = []
        inp = tgt[:, 0]
        for t in range(1, tgt.size(1)):
            logits, hid, _ = self.dec(inp.unsqueeze(1), enc, hid, mask)
            outputs.append(logits)
            teacher_force = random.random() < tf_ratio
            inp = tgt[:, t] if teacher_force else logits.argmax(dim=1)
        return torch.stack(outputs, dim=1)

# =====================
# 推理与评估 (适配并行)
# =====================

def greedy(model, src, tv, device):
    model.eval()
    with torch.amp.autocast('cuda'):
        enc, hid = model.enc(src)
        mask = src != 0
        B = src.size(0)
        inp = torch.full((B,), tv.sos, device=device, dtype=torch.long)
        res = []
        for _ in range(MAX_LEN):
            logits, hid, _ = model.dec(inp.unsqueeze(1), enc, hid, mask)
            pred = logits.argmax(dim=1)
            res.append(pred)
            inp = pred
            if (pred == tv.eos).all(): break
        return torch.stack(res, dim=1)

def beam(model, src, tv, device, alpha=0.7):
    model.eval()
    with torch.amp.autocast('cuda'):
        enc, hid = model.enc(src)
        mask = src != 0
        beams = [([tv.sos], 0.0, hid)]
        completed = []
        for _ in range(MAX_LEN):
            new_beams = []
            for seq, score, h in beams:
                if seq[-1] == tv.eos:
                    completed.append((seq, score)); continue
                inp = torch.tensor([[seq[-1]]], device=device, dtype=torch.long)
                logits, nh, _ = model.dec(inp, enc, h, mask)
                logp = torch.log_softmax(logits, dim=-1)
                topv, topi = torch.topk(logp, BEAM_SIZE)
                for i in range(BEAM_SIZE):
                    new_beams.append((seq + [topi[0,i].item()], score + topv[0,i].item(), nh))
            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:BEAM_SIZE]
            if not beams: break
        completed.extend([(b[0], b[1]) for b in beams])
        best = max(completed, key=lambda x: x[1]/(len(x[0])**alpha))[0]
        return best[1:]

def evaluate(model, loader, tv, mode, device):
    model.eval()
    P, R = [], []
    with torch.no_grad():
        for s, t in loader:
            s = s.to(device)
            if mode == "greedy":
                out = greedy(model, s, tv, device)
            else:
                out = [beam(model, s[i:i+1], tv, device) for i in range(s.size(0))]
            for i in range(len(out)):
                p_idx = out[i].tolist() if isinstance(out[i], torch.Tensor) else out[i]
                p = [tv.idx2token[x] for x in p_idx if x > 3]
                r = [tv.idx2token[x] for x in t[i].tolist() if x > 3]
                P.append(p); R.append([r])
    return corpus_bleu(R, P, smoothing_function=SmoothingFunction().method4)

def evaluate_loss(model, loader, crit, device):
    model.eval()
    total = 0
    with torch.no_grad():
        for s, t in loader:
            s, t = s.to(device), t.to(device)
            with torch.amp.autocast('cuda'):
                out = model(s, t, tf_ratio=0.0)
                loss = crit(out.reshape(-1, out.size(-1)), t[:, 1:].reshape(-1))
                total += loss.item()
    return total / len(loader)

# =====================
# 核心进程 Worker
# =====================

def worker(gpu_id, tasks):
    device = torch.device(f"cuda:{gpu_id}")
    sv = Vocab(os.path.join(DATA_DIR, "src.vocab"))
    tv = Vocab(os.path.join(DATA_DIR, "tgt.vocab"))
    
    # 数据加载
    train_ld = DataLoader(NMTDataset(f"{DATA_DIR}/train.src", f"{DATA_DIR}/train.tgt", sv, tv), 
                          BATCH, True, collate_fn=collate, num_workers=4, pin_memory=True)
    valid_ld = DataLoader(NMTDataset(f"{DATA_DIR}/valid.src", f"{DATA_DIR}/valid.tgt", sv, tv), 
                          BATCH, False, collate_fn=collate, num_workers=4, pin_memory=True)

    log_path = os.path.join(MODEL_DIR, f"log_gpu{gpu_id}.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f: 
            f.write("rnn,attn,policy,decode,epoch,t_loss,v_loss,bleu\n")

    for rnn_t, attn_t, policy, decode_t in tasks:
        print(f"开始配置: GPU {gpu_id} | {rnn_t}-{attn_t}-{policy}-{decode_t}")
        
        # 初始化模型、优化器、缩放器
        model = Seq2Seq(
            Encoder(len(sv.idx2token), rnn_t), 
            Decoder(len(tv.idx2token), rnn_t, attn_t)
        ).to(device)
        
        opt = optim.Adam(model.parameters(), lr=LR)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2)
        crit = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
        scaler = torch.amp.GradScaler('cuda')
        
        # 严格执行实验策略
        tf_val = 1.0 if policy == "teacher_forcing" else 0.0
        best_bleu = 0.0

        for ep in range(1, EPOCHS + 1):
            model.train()
            total_train_loss = 0
            
            # 训练阶段 (去掉了 pbar)
            for s, t in train_ld:
                s, t = s.to(device), t.to(device)
                opt.zero_grad()
                
                with torch.amp.autocast('cuda'):
                    # 注意：这里调用的是模型定义的 tf_ratio
                    out = model(s, t, tf_ratio=tf_val)
                    # 损失计算排除第一个 SOS 标志
                    loss = crit(out.reshape(-1, out.size(-1)), t[:, 1:].reshape(-1))
                
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                scaler.step(opt)
                scaler.update()
                total_train_loss += loss.item()

            # 验证与评估
            avg_t_loss = total_train_loss / len(train_ld)
            v_loss = evaluate_loss(model, valid_ld, crit, device)
            bleu = evaluate(model, valid_ld, tv, decode_t, device)
            
            scheduler.step(v_loss)
            
            # 记录日志
            with open(log_path, "a") as f:
                f.write(f"{rnn_t},{attn_t},{policy},{decode_t},{ep},{avg_t_loss:.4f},{v_loss:.4f},{bleu:.4f}\n")
            
            # 简化的进度打印，不会导致并行冲突
            if ep % 5 == 0 or ep == 1:
                print(f"进度: GPU{gpu_id} | {rnn_t}-{attn_t}-{policy} | Ep {ep}/{EPOCHS} | BLEU: {bleu:.4f}")

            # 保存最优模型
            if bleu > best_bleu:
                best_bleu = bleu
                torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{rnn_t}_{attn_t}_{policy}_{decode_t}_best.pth"))

# =====================
# 主入口
# =====================

if __name__ == "__main__":
    configs = []
    for r in ["GRU", "LSTM"]:
        for a in ["dot", "multiplicative", "additive"]:
            for p in ["teacher_forcing", "free_running"]:
                for d in ["greedy", "beam"]:
                    configs.append((r, a, p, d))
    
    num_gpus = torch.cuda.device_count()
    mp.set_start_method('spawn', force=True)
    processes = []
    for i in range(num_gpus):
        p = mp.Process(target=worker, args=(i, configs[i::num_gpus]))
        p.start(); processes.append(p)
    for p in processes: p.join()

    # 合并结果
    df = pd.concat([pd.read_csv(os.path.join(MODEL_DIR, f"log_gpu{i}.csv")) for i in range(num_gpus)])
    df.to_csv(os.path.join(MODEL_DIR, "experiment_log.csv"), index=False)
    print("✨ 全部完成！结果已存入 experiment_log.csv")
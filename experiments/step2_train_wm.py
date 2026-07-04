#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train LSTM world model for reader knowledge state prediction on GPU."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import BATCH_SIZE, CORPUS_DIR, EPOCHS, HIDDEN_DIM, HISTORY_K, RESULTS_DIR, SEED, STATE_DIM

np.random.seed(SEED)
torch.manual_seed(SEED)


class ReadingWorldModel(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=HIDDEN_DIM, state_dim=STATE_DIM):
        super().__init__()
        self.encoder = nn.Linear(input_dim, state_dim)
        self.lstm = nn.LSTM(state_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, input_dim),
        )
        self.boundary_cls = nn.Linear(hidden_dim, 4)  # lang/culture/cog/none

    def forward(self, x):
        # x: (B, T, 4)
        h = self.encoder(x)
        out, _ = self.lstm(h)
        pred = self.predictor(out[:, -1, :])
        boundary_logits = self.boundary_cls(out[:, -1, :])
        return pred, boundary_logits


def state_to_vec(st):
    return [st["role_understanding"], st["culture_schema"],
            st["boundary_intensity"], st["narrative_grasp"]]


def main():
    print("=" * 60)
    print("Step 2: Train Reading World Model (LSTM)")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    with open(CORPUS_DIR / "reading_states.json") as f:
        states = json.load(f)

    # Group by novel
    from collections import defaultdict
    by_novel = defaultdict(list)
    for s in states:
        by_novel[s["novel_id"]].append(s)
    for k in by_novel:
        by_novel[k].sort(key=lambda x: x["chapter"])

    X_seq, Y_seq, B_seq = [], [], []
    type_map = {"language": 0, "culture": 1, "cognition": 2, "none": 3}
    for novel_id, seq in by_novel.items():
        vecs = [state_to_vec(s) for s in seq]
        labels = [type_map.get(s["boundary_type"], 3) for s in seq]
        for i in range(HISTORY_K, len(seq)):
            X_seq.append(vecs[i - HISTORY_K:i])
            Y_seq.append(vecs[i])
            B_seq.append(labels[i])

    X = torch.tensor(np.array(X_seq), dtype=torch.float32)
    Y = torch.tensor(np.array(Y_seq), dtype=torch.float32)
    B = torch.tensor(np.array(B_seq), dtype=torch.long)
    loader = DataLoader(TensorDataset(X, Y, B), batch_size=BATCH_SIZE, shuffle=True)

    model = ReadingWorldModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []

    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for xb, yb, bb in loader:
            xb, yb, bb = xb.to(device), yb.to(device), bb.to(device)
            pred, blogits = model(xb)
            loss = nn.MSELoss()(pred, yb) + 0.3 * nn.CrossEntropyLoss()(blogits, bb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        avg = total / len(loader)
        history.append({"epoch": epoch + 1, "loss": round(avg, 6)})
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}, loss={avg:.6f}")

    train_time = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0

    ckpt = RESULTS_DIR / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt / "reading_world_model.pt")

    # Validation MSE
    model.eval()
    with torch.no_grad():
        preds, _ = model(X.to(device))
        mse = nn.MSELoss()(preds, Y.to(device)).item()
        cos = torch.nn.functional.cosine_similarity(preds, Y.to(device), dim=1).mean().item()

    meta = {
        "train_sequences": len(X_seq),
        "epochs": EPOCHS,
        "train_time_s": round(train_time, 2),
        "peak_vram_gb": round(peak_vram, 2),
        "val_mse": round(mse, 6),
        "val_cosine": round(float(cos), 4),
        "history": history,
    }
    with open(ckpt / "train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"MSE={mse:.6f}, Cosine={cos:.4f}, time={train_time:.1f}s, VRAM={peak_vram:.1f}GB")


if __name__ == "__main__":
    main()
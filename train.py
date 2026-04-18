"""
AlphaGo SL Policy Network 학습.

사용법:
    python train.py

특징:
  - CUDA + AMP (fp16 혼합 정밀도)
  - 온더플라이 17채널 특징 계산 (DataLoader 워커)
  - 8방향 대칭 증강
  - Early Stopping (patience=10)
  - 매 epoch 체크포인트 저장
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from dataset import GoDataset, load_snapshots_to_shm, cleanup_shm, SNAP_PATH
from model import PolicyNet, count_parameters

# ── 하이퍼파라미터 ─────────────────────────────────────────
NPZ_PATH    = os.path.join("data", "processed", "compact_moves.npz")
CKPT_DIR    = "checkpoints"
BATCH_SIZE  = 512
# Windows: num_workers>0 는 if __name__=='__main__' 안에서만 동작.
# SharedMemory 사용 시 num_workers=0 으로도 DataLoader가 빠름 (~150ms/batch).
# GPU forward+backward가 ~4040ms/batch이므로 DataLoader는 병목이 아님.
NUM_WORKERS = 0
LR          = 2e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS  = 50
PATIENCE    = 10          # Early Stopping patience (epochs)
VAL_RATIO   = 0.1
SEED        = 42
LOG_EVERY   = 200         # 스텝마다 로그 출력
# ──────────────────────────────────────────────────────────


def accuracy(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    preds = log_probs.argmax(dim=1)
    return (preds == labels).float().mean().item()


def top5_accuracy(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    top5 = log_probs.topk(5, dim=1).indices
    match = (top5 == labels.unsqueeze(1)).any(dim=1)
    return match.float().mean().item()


def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss, total_acc, total_top5, n = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for feats, labels in loader:
            feats  = feats.to(device)
            labels = labels.to(device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                log_probs = model(feats)
                loss      = loss_fn(log_probs, labels)
            b = feats.size(0)
            total_loss += loss.item() * b
            total_acc  += accuracy(log_probs, labels) * b
            total_top5 += top5_accuracy(log_probs, labels) * b
            n += b
    model.train()
    return total_loss / n, total_acc / n, total_top5 / n


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    # ── 보드 스냅샷 SharedMemory 로드 (1회, ~8초) ────────────
    import atexit
    shm_name = load_snapshots_to_shm(SNAP_PATH)
    atexit.register(cleanup_shm)

    # ── 데이터셋 분할 ──────────────────────────────────────
    print("\nPreparing dataset split...")
    train_idx, val_idx = GoDataset.train_val_split(NPZ_PATH, VAL_RATIO, SEED)
    train_ds = GoDataset(NPZ_PATH, augment=True,  indices=train_idx, shm_name=shm_name)
    val_ds   = GoDataset(NPZ_PATH, augment=False, indices=val_idx,   shm_name=shm_name)
    print(f"Train : {len(train_ds):>10,} positions")
    print(f"Val   : {len(val_ds):>10,} positions")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    # ── 모델 / 옵티마이저 ──────────────────────────────────
    model = PolicyNet().to(device)
    print(f"\nModel parameters : {count_parameters(model):,}")

    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = MAX_EPOCHS * len(train_loader)
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps)
    loss_fn     = nn.NLLLoss()
    scaler      = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs(CKPT_DIR, exist_ok=True)

    # ── Early Stopping 상태 ────────────────────────────────
    best_val_acc = 0.0
    no_improve   = 0

    # ── 학습 루프 ──────────────────────────────────────────
    print("\nStarting training...\n")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc  = 0.0
        step_count = 0
        t_epoch    = time.time()

        for step, (feats, labels) in enumerate(train_loader, 1):
            feats  = feats.to(device)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                log_probs = model(feats)
                loss      = loss_fn(log_probs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            acc = accuracy(log_probs.detach(), labels)
            epoch_loss += loss.item()
            epoch_acc  += acc
            step_count += 1

            if step % LOG_EVERY == 0:
                avg_loss = epoch_loss / step_count
                avg_acc  = epoch_acc  / step_count
                lr_now   = optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch:>3} step {step:>5}/{len(train_loader)}"
                      f"  loss={avg_loss:.4f}  acc={avg_acc:.4f}  lr={lr_now:.2e}")

        # ── Epoch 요약 ─────────────────────────────────────
        train_loss = epoch_loss / step_count
        train_acc  = epoch_acc  / step_count

        val_loss, val_acc, val_top5 = evaluate(model, val_loader, device, loss_fn)
        elapsed = time.time() - t_epoch

        print(f"\nEpoch {epoch:>3}/{MAX_EPOCHS}"
              f"  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}"
              f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
              f"  val_top5={val_top5:.4f}"
              f"  time={elapsed:.0f}s")

        # ── 체크포인트 ─────────────────────────────────────
        ckpt = {
            "epoch":    epoch,
            "model":    model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_acc":  val_acc,
        }
        torch.save(ckpt, os.path.join(CKPT_DIR, "last.pth"))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve   = 0
            torch.save(ckpt, os.path.join(CKPT_DIR, "best.pth"))
            print(f"  ✓ New best val_acc={best_val_acc:.4f}  saved best.pth")
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

        print()

    print(f"\nTraining complete. Best val_acc = {best_val_acc:.4f}")
    print(f"Best model: {os.path.join(CKPT_DIR, 'best.pth')}")


if __name__ == "__main__":
    main()

"""
AlphaGo Policy + Value Network 결합 학습.

사용법:
    python train.py

특징:
  - CUDA + AMP (fp16 혼합 정밀도)
  - 온더플라이 17채널 특징 계산 (DataLoader 워커)
  - 8방향 대칭 증강
  - Early Stopping (patience=10)
  - 매 epoch 체크포인트 저장
  - policy_loss + VALUE_WEIGHT * value_loss 결합 학습
  - value_target=0 (불명 게임)은 value loss에서 제외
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
from model import PolicyValueNet, count_parameters

# ── 하이퍼파라미터 ─────────────────────────────────────────
NPZ_PATH      = os.path.join("data", "processed", "compact_moves.npz")
CKPT_DIR      = "checkpoints"
BATCH_SIZE    = 512
NUM_WORKERS   = 0
LR            = 2e-3
WEIGHT_DECAY  = 1e-4
MAX_EPOCHS    = 50
PATIENCE      = 10
VAL_RATIO     = 0.1
SEED          = 42
LOG_EVERY     = 200
VALUE_WEIGHT  = 0.5   # value loss 가중치
# ──────────────────────────────────────────────────────────


def accuracy(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    preds = log_probs.argmax(dim=1)
    return (preds == labels).float().mean().item()


def top5_accuracy(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    top5 = log_probs.topk(5, dim=1).indices
    match = (top5 == labels.unsqueeze(1)).any(dim=1)
    return match.float().mean().item()


def value_loss_masked(value_pred: torch.Tensor, value_target: torch.Tensor) -> torch.Tensor:
    """
    value_target == 0 (불명 게임)은 loss 계산에서 제외.
    알려진 결과가 없으면 0 반환.
    """
    mask = value_target != 0.0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=value_pred.device)
    return nn.functional.mse_loss(value_pred.squeeze(-1)[mask], value_target[mask])


def evaluate(model, loader, device):
    model.eval()
    total_policy_loss = 0.0
    total_value_loss  = 0.0
    total_acc   = 0.0
    total_top5  = 0.0
    n = 0
    nll_fn = nn.NLLLoss()

    with torch.no_grad():
        for feats, labels, vt in loader:
            feats  = feats.to(device)
            labels = labels.to(device, dtype=torch.long)
            vt     = vt.to(device)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                log_probs, value = model(feats)
                pl = nll_fn(log_probs, labels)
                vl = value_loss_masked(value, vt)

            b = feats.size(0)
            total_policy_loss += pl.item() * b
            total_value_loss  += vl.item() * b
            total_acc         += accuracy(log_probs, labels) * b
            total_top5        += top5_accuracy(log_probs, labels) * b
            n += b

    model.train()
    return (
        total_policy_loss / n,
        total_value_loss  / n,
        total_acc  / n,
        total_top5 / n,
    )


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
    model = PolicyValueNet().to(device)
    print(f"\nModel parameters : {count_parameters(model):,}")

    optimizer   = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = MAX_EPOCHS * len(train_loader)
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps)
    nll_fn      = nn.NLLLoss()
    scaler      = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs(CKPT_DIR, exist_ok=True)

    # ── 이전 체크포인트 이어서 학습 ────────────────────────
    start_epoch  = 1
    best_val_acc = 0.0
    no_improve   = 0
    last_ckpt    = os.path.join(CKPT_DIR, "last.pth")
    if os.path.exists(last_ckpt):
        print(f"\nResuming from {last_ckpt} ...")
        ckpt = torch.load(last_ckpt, map_location=device)
        try:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch  = ckpt["epoch"] + 1
            best_val_acc = ckpt.get("val_acc", 0.0)
            no_improve   = ckpt.get("no_improve", 0)
            print(f"  Resumed at epoch {start_epoch}  best_val_acc={best_val_acc:.4f}")
        except Exception as e:
            print(f"  Resume failed ({e}), starting fresh.")
            start_epoch = 1

    # ── 학습 루프 ──────────────────────────────────────────
    print("\nStarting training...\n")
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        model.train()
        ep_policy_loss = 0.0
        ep_value_loss  = 0.0
        ep_acc         = 0.0
        step_count     = 0
        t_epoch        = time.time()

        for step, (feats, labels, vt) in enumerate(train_loader, 1):
            feats  = feats.to(device)
            labels = labels.to(device, dtype=torch.long)
            vt     = vt.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                log_probs, value = model(feats)
                pl   = nll_fn(log_probs, labels)
                vl   = value_loss_masked(value, vt)
                loss = pl + VALUE_WEIGHT * vl

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            acc = accuracy(log_probs.detach(), labels)
            ep_policy_loss += pl.item()
            ep_value_loss  += vl.item()
            ep_acc         += acc
            step_count     += 1

            if step % LOG_EVERY == 0:
                avg_pl  = ep_policy_loss / step_count
                avg_vl  = ep_value_loss  / step_count
                avg_acc = ep_acc         / step_count
                lr_now  = optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch:>3} step {step:>5}/{len(train_loader)}"
                      f"  p_loss={avg_pl:.4f}  v_loss={avg_vl:.4f}"
                      f"  acc={avg_acc:.4f}  lr={lr_now:.2e}")

        # ── Epoch 요약 ─────────────────────────────────────
        train_policy_loss = ep_policy_loss / step_count
        train_value_loss  = ep_value_loss  / step_count
        train_acc         = ep_acc         / step_count

        val_pl, val_vl, val_acc, val_top5 = evaluate(model, val_loader, device)
        elapsed = time.time() - t_epoch

        print(f"\nEpoch {epoch:>3}/{MAX_EPOCHS}"
              f"  train_p={train_policy_loss:.4f}  train_v={train_value_loss:.4f}"
              f"  train_acc={train_acc:.4f}"
              f"  val_p={val_pl:.4f}  val_v={val_vl:.4f}"
              f"  val_acc={val_acc:.4f}  val_top5={val_top5:.4f}"
              f"  time={elapsed:.0f}s")

        # ── 체크포인트 ─────────────────────────────────────
        ckpt = {
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "val_acc":    val_acc,
            "no_improve": no_improve,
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

"""
DataLoader 속도 테스트.

SharedMemory로 5.3GB를 메인 프로세스에서 한 번 RAM에 올린 뒤
num_workers=0 / 4 각각 측정한다.

사용법:
    python speed_test.py
"""

import atexit
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import GoDataset, load_snapshots_to_shm, cleanup_shm, SNAP_PATH
from model import PolicyValueNet, count_parameters

NPZ      = "data/processed/compact_moves.npz"
BATCHES  = 50
BATCH_SZ = 512    # train.py 실제 배치 크기와 동일
WORKERS  = 0      # Windows: num_workers=4는 IPC 오버헤드 있음, 0이 더 안전


def run():
    # ── SharedMemory에 스냅샷 로드 (메인 프로세스에서 1회) ──
    shm_name = load_snapshots_to_shm(SNAP_PATH)
    atexit.register(cleanup_shm)

    # ── 데이터셋 ──────────────────────────────────────────
    train_idx, _ = GoDataset.train_val_split(NPZ, val_ratio=0.05)
    train_ds = GoDataset(NPZ, augment=True, indices=train_idx, shm_name=shm_name)
    print(f"Train positions : {len(train_ds):,}")

    loader = DataLoader(
        train_ds,
        batch_size=BATCH_SZ,
        shuffle=True,
        num_workers=WORKERS,
        pin_memory=(WORKERS == 0 and torch.cuda.is_available()),
    )

    # ── 모델 ──────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = PolicyValueNet().to(device)
    print(f"Device : {device}  |  Params: {count_parameters(model):,}")
    print(f"num_workers={WORKERS}  batch_size={BATCH_SZ}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn   = nn.NLLLoss()
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model.train()
    t0 = time.time()
    run_loss, run_correct, n = 0.0, 0, 0

    for feats, labels, _vt in loader:
        feats  = feats.to(device)
        labels = labels.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
            log_probs, _value = model(feats)
            loss              = loss_fn(log_probs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        run_loss    += loss.item()
        run_correct += (log_probs.argmax(1) == labels).sum().item()
        n           += 1

        if n % 10 == 0:
            elapsed = time.time() - t0
            inst = (time.time() - t0) / n  # 누적 평균
            print(
                f"batch {n:3d} | loss {run_loss/n:.4f} | "
                f"acc {run_correct/(n*BATCH_SZ):.4f} | "
                f"avg {elapsed/n*1000:.0f}ms/batch",
                flush=True,
            )
        if n >= BATCHES:
            break

    elapsed = time.time() - t0
    print(f"\n--- Done: {n} batches in {elapsed:.1f}s ---")
    print(f"avg : {elapsed/n*1000:.0f}ms/batch  "
          f"({BATCH_SZ*n/elapsed:.0f} samples/s)")
    epoch_h = 57658 * (elapsed / n) / 3600   # 57658 = batches/epoch @ bs=256
    print(f"1 epoch 예상 (~57k batches @ bs=512): "
          f"{epoch_h:.1f}h")


if __name__ == "__main__":
    run()

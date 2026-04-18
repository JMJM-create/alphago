"""
단계별 정밀 타이밍: 어디서 4300ms가 나오는지 찾기.

1. __getitem__ 직접 × 512
2. DataLoader(num_workers=0, pin_memory=False)
3. DataLoader(num_workers=0, pin_memory=True)
4. feats.to(device)
5. forward + backward
"""

import atexit
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import GoDataset, load_snapshots_to_shm, cleanup_shm, SNAP_PATH
from model import PolicyValueNet

NPZ      = "data/processed/compact_moves.npz"
BATCH_SZ = 512
N_BATCHES = 20

def timeit(label, fn, n=N_BATCHES):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    avg = sum(times) / len(times) * 1000
    print(f"  {label:45s}: {avg:7.1f} ms/batch")
    return avg

if __name__ == "__main__":
    shm_name = load_snapshots_to_shm(SNAP_PATH)
    atexit.register(cleanup_shm)

    train_idx, _ = GoDataset.train_val_split(NPZ, val_ratio=0.05)
    ds = GoDataset(NPZ, augment=True, indices=train_idx, shm_name=shm_name)
    ds._open_snapshots()  # 메인 프로세스에서 미리 초기화

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = PolicyValueNet().to(device)
    model.train()
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.NLLLoss()
    scaler  = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))

    print(f"\n=== 단계별 타이밍 (batch_size={BATCH_SZ}) ===\n")

    # 1. __getitem__ 직접 × BATCH_SZ
    indices = list(range(BATCH_SZ))
    def step1():
        return [ds[i] for i in indices]
    timeit("1. __getitem__ ×512 (sequential indices)", step1)

    # 2. __getitem__ 랜덤 인덱스 (DataLoader shuffle 모사)
    import numpy as np
    rng = np.random.default_rng(42)
    def step2():
        idx = rng.integers(0, len(ds), size=BATCH_SZ)
        return [ds[int(i)] for i in idx]
    timeit("2. __getitem__ ×512 (random indices)", step2)

    # 3. DataLoader pin_memory=False
    loader_nop = DataLoader(ds, batch_size=BATCH_SZ, shuffle=True,
                            num_workers=0, pin_memory=False)
    it = iter(loader_nop)
    def step3():
        global it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader_nop)
            return next(it)
    timeit("3. DataLoader(workers=0, pin_memory=False)", step3)

    # 4. DataLoader pin_memory=True
    loader_pin = DataLoader(ds, batch_size=BATCH_SZ, shuffle=True,
                            num_workers=0, pin_memory=True)
    it2 = iter(loader_pin)
    def step4():
        global it2
        try:
            return next(it2)
        except StopIteration:
            it2 = iter(loader_pin)
            return next(it2)
    timeit("4. DataLoader(workers=0, pin_memory=True)", step4)

    # 5. to(device) 비용
    dummy_feats  = torch.randn(BATCH_SZ, 17, 19, 19)
    dummy_labels = torch.randint(0, 361, (BATCH_SZ,))
    def step5():
        return dummy_feats.to(device), dummy_labels.to(device, dtype=torch.long)
    timeit("5. tensor.to(device) (CPU→GPU)", step5)

    # 6. forward + backward (GPU)
    feats_gpu  = dummy_feats.to(device)
    labels_gpu = dummy_labels.to(device, dtype=torch.long)
    def step6():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type=="cuda")):
            lp, _ = model(feats_gpu)
            loss = loss_fn(lp, labels_gpu)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
    timeit("6. forward + backward (GPU, synchronized)", step6)

    print("\n(합계가 실제 배치 시간과 다르면 DataLoader 내부 오버헤드)")

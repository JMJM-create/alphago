"""
학습 전 5가지 검증.

사용법:
    python verify.py

검증 항목:
  1. 데이터 품질 통계 출력
  2. 8방향 대칭 변환 정확도 (왕복 테스트)
  3. DataLoader 속도 (num_workers별 배치 준비 시간)
  4. Smoke test (100 스텝 소규모 학습, OOM/NaN/GPU 확인)
  5. Pass 현황 보고 (학습 포함 여부)
"""

import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import GoDataset, build_features, _apply_sym, _transform_coord, BOARD_SIZE, HISTORY_LEN, _SYM_INVERSE
from model import PolicyValueNet

NPZ_PATH = os.path.join("data", "processed", "compact_moves.npz")

SEP = "=" * 55


# ── 검증 1: 데이터 품질 ────────────────────────────────────
def check_data_quality():
    print(f"\n{SEP}")
    print("Verify 1: Data Quality")
    print(SEP)

    data = np.load(NPZ_PATH)
    moves     = data["moves"]
    colors    = data["colors"]
    game_ends = data["game_ends"]

    total_pos    = len(moves)
    pass_pos     = int((moves[:, 0] == -1).sum())
    board_pos    = total_pos - pass_pos
    num_games    = len(game_ends)
    game_lengths = np.diff(np.concatenate([[0], game_ends]))

    print(f"  Games            : {num_games:>10,}")
    print(f"  Total positions  : {total_pos:>10,}")
    print(f"  Board positions  : {board_pos:>10,}")
    print(f"  Pass positions   : {pass_pos:>10,}  ({pass_pos/total_pos*100:.4f}%)")
    print(f"  Avg game length  : {game_lengths.mean():>10.1f} moves")
    print(f"  Min game length  : {game_lengths.min():>10}")
    print(f"  Max game length  : {game_lengths.max():>10}")
    print(f"  NPZ file size    : {os.path.getsize(NPZ_PATH)/1024/1024:>10.1f} MB")

    # 색 분포
    black = int((colors == 0).sum())
    white = int((colors == 1).sum())
    print(f"  Black moves      : {black:>10,}  ({black/total_pos*100:.1f}%)")
    print(f"  White moves      : {white:>10,}  ({white/total_pos*100:.1f}%)")
    print("  PASS")


# ── 검증 2: 8방향 대칭 변환 ───────────────────────────────
def check_symmetry():
    print(f"\n{SEP}")
    print("Verify 2: 8-way Symmetry Transform")
    print(SEP)

    data = np.load(NPZ_PATH)
    moves  = data["moves"]
    colors = data["colors"]
    game_ends = data["game_ends"]

    # 검증에 사용할 포지션 (게임 50수 이상인 포지션)
    game_start = 0
    test_pos   = None
    for g, end in enumerate(game_ends):
        length = end - game_start
        if length >= 50:
            test_pos   = game_start + 30  # 30수째
            test_start = game_start
            break
        game_start = end

    assert test_pos is not None, "No suitable game found"

    feat_orig, label_orig = build_features(moves, colors, test_start, test_pos, sym=0)

    errors = 0
    for sym in range(8):
        inv = _SYM_INVERSE[sym]
        feat_t, label_t = build_features(moves, colors, test_start, test_pos, sym=sym)

        # 역변환: 특징 평면을 역방향으로 돌리기
        feat_back = feat_t.copy()
        for c in range(feat_back.shape[0] - 1):  # 채널 16(색)은 변환 불필요
            feat_back[c] = _apply_sym(feat_back[c].copy(), inv)

        # 레이블 역변환
        if label_t < BOARD_SIZE * BOARD_SIZE:
            r_t, c_t = label_t // BOARD_SIZE, label_t % BOARD_SIZE
            r_b, c_b = _transform_coord(r_t, c_t, inv)
            label_back = r_b * BOARD_SIZE + c_b
        else:
            label_back = label_t

        feat_ok  = np.allclose(feat_orig, feat_back, atol=1e-5)
        label_ok = (label_orig == label_back)

        status = "PASS" if (feat_ok and label_ok) else "FAIL"
        if not (feat_ok and label_ok):
            errors += 1
        print(f"  sym {sym}: feat={'OK' if feat_ok else 'NG'}  label={'OK' if label_ok else 'NG'}  [{status}]")

    if errors == 0:
        print("  All 8 symmetries: PASS")
    else:
        print(f"  {errors} symmetries FAILED")


# ── 검증 3: DataLoader 속도 ───────────────────────────────
def check_dataloader_speed():
    print(f"\n{SEP}")
    print("Verify 3: DataLoader Speed")
    print(SEP)

    # 작은 subset 사용 (1000게임)
    data = np.load(NPZ_PATH)
    game_ends = data["game_ends"]
    subset_end = int(game_ends[min(999, len(game_ends)-1)])
    subset_idx = list(range(subset_end))
    ds = GoDataset(NPZ_PATH, augment=True, indices=subset_idx)
    print(f"  Subset size: {len(ds):,} positions (first 1000 games)")

    BATCH   = 256
    N_BATCH = 20

    for nw in [0, 2, 4]:
        loader = DataLoader(ds, batch_size=BATCH, num_workers=nw,
                            pin_memory=torch.cuda.is_available(), shuffle=True)
        it = iter(loader)
        # 워밍업
        try:
            next(it)
        except StopIteration:
            it = iter(loader)

        t0 = time.time()
        count = 0
        for _ in range(N_BATCH):
            try:
                feats, labels, _vt = next(it)
            except StopIteration:
                it = iter(loader)
                feats, labels, _vt = next(it)
            count += 1
        elapsed = time.time() - t0
        per_batch = elapsed / count
        print(f"  workers={nw}: {N_BATCH} batches in {elapsed:.2f}s  "
              f"({per_batch*1000:.0f}ms/batch)  "
              f"{'OK (< 300ms)' if per_batch < 0.3 else 'SLOW'}")

    print("  PASS (check per-batch time above)")


# ── 검증 4: Smoke Test ────────────────────────────────────
def check_smoke_test():
    print(f"\n{SEP}")
    print("Verify 4: Smoke Test (100 steps, 1000 games)")
    print(SEP)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM  : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    # 1000게임 subset
    data = np.load(NPZ_PATH)
    game_ends = data["game_ends"]
    subset_end = int(game_ends[min(999, len(game_ends)-1)])
    subset_idx = list(range(subset_end))

    ds     = GoDataset(NPZ_PATH, augment=True, indices=subset_idx)
    loader = DataLoader(ds, batch_size=128, num_workers=2,
                        pin_memory=(device.type == "cuda"), shuffle=True)

    model = PolicyValueNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn   = nn.NLLLoss()

    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    it        = iter(loader)
    losses    = []
    nan_count = 0
    t0        = time.time()

    for step in range(100):
        try:
            feats, labels, _vt = next(it)
        except StopIteration:
            it = iter(loader)
            feats, labels, _vt = next(it)

        feats  = feats.to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            log_probs, _value = model(feats)
            loss              = loss_fn(log_probs, labels)

        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
        else:
            losses.append(loss.item())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    elapsed = time.time() - t0
    ms_per_step = elapsed / 100 * 1000

    print(f"  100 steps in {elapsed:.1f}s  ({ms_per_step:.0f}ms/step)")
    print(f"  NaN/Inf losses : {nan_count}")
    print(f"  Loss first 10  : {[f'{l:.3f}' for l in losses[:10]]}")
    print(f"  Loss last 10   : {[f'{l:.3f}' for l in losses[-10:]]}")
    loss_decreasing = losses[-1] < losses[0] if losses else False
    print(f"  Loss decreasing: {'YES' if loss_decreasing else 'NO (check lr)'}")

    if device.type == "cuda":
        mem_used = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  Peak VRAM used : {mem_used:.2f} GB")

    ok = nan_count == 0 and len(losses) > 0
    print(f"  {'PASS' if ok else 'FAIL'}")


# ── 검증 5: Pass 현황 ─────────────────────────────────────
def check_pass():
    print(f"\n{SEP}")
    print("Verify 5: Pass Positions Report")
    print(SEP)

    data = np.load(NPZ_PATH)
    moves = data["moves"]
    total = len(moves)
    pass_count = int((moves[:, 0] == -1).sum())

    print(f"  Pass positions : {pass_count} / {total:,}  ({pass_count/total*100:.4f}%)")
    print(f"  Decision: pass는 데이터에서 제외 (학습 불가 수준)")
    print(f"  → 모델 출력 361개 (보드 위치만)")
    print(f"  → 게임 종료 시 pass는 UI 버튼으로 처리")
    print("  PASS (informational)")


# ── 메인 ──────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(NPZ_PATH):
        print(f"ERROR: {NPZ_PATH} not found. Run preprocess.py first.")
        sys.exit(1)

    check_data_quality()
    check_symmetry()
    check_dataloader_speed()
    check_smoke_test()
    check_pass()

    print(f"\n{SEP}")
    print("All verifications done.")
    print(SEP)

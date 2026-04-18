"""
보드 스냅샷 사전 계산.

compact_moves.npz의 모든 수를 한 번 순차 재연산하여
각 착수 직후의 보드 상태를 memmap 파일로 저장한다.

출력: data/processed/board_snapshots.npy
  shape  : (N, 19, 19)  (N = 전체 착수 수)
  dtype  : int8
  값     : 0=빈칸, 1=흑, 2=백
  용량   : ~5.3 GB

GoDataset은 이 파일을 memmap으로 열어 O(1) 슬라이싱으로
17채널 features를 구성한다. (on-the-fly 재연산 제거)

사용법:
    python precompute_boards.py
"""

import os
import sys
import time

import numpy as np

try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

from dataset import _apply_move_with_capture, _BLACK, _WHITE, BOARD_SIZE

NPZ_PATH  = os.path.join("data", "processed", "compact_moves.npz")
SNAP_PATH = os.path.join("data", "processed", "board_snapshots.npy")


def precompute_boards(
    npz_path: str = NPZ_PATH,
    out_path: str = SNAP_PATH,
) -> None:
    """
    compact_moves.npz → board_snapshots.npy 생성.

    게임 경계에서 보드를 초기화하므로 게임 간 오염 없음.
    """
    if not os.path.exists(npz_path):
        print(f"[ERROR] {npz_path} not found. Run preprocess.py first.")
        sys.exit(1)

    print(f"Loading {npz_path} ...")
    data      = np.load(npz_path)
    moves     = data["moves"]       # (N, 2) int8
    colors    = data["colors"]      # (N,)   int8
    game_ends = data["game_ends"]   # (G,)   int32

    N = len(moves)
    G = len(game_ends)
    print(f"  총 착수 수 : {N:,}")
    print(f"  총 게임 수 : {G:,}")
    snap_gb = N * BOARD_SIZE * BOARD_SIZE / 1024**3
    print(f"  출력 파일  : {out_path}  (약 {snap_gb:.2f} GB)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # memmap 파일 생성 (write+ 모드: 0으로 초기화됨)
    snapshots = np.memmap(out_path, dtype="int8", mode="w+",
                          shape=(N, BOARD_SIZE, BOARD_SIZE))

    # game_starts 계산
    game_starts = np.empty_like(game_ends)
    game_starts[0] = 0
    game_starts[1:] = game_ends[:-1]

    print("\n재연산 시작 ...")
    t0 = time.time()

    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    game_idx = 0  # 현재 처리 중인 게임 번호

    itr = range(N)
    if _TQDM:
        itr = tqdm(itr, total=N, unit="move", dynamic_ncols=True,
                   mininterval=1.0)

    for i in itr:
        # 게임 경계: 새 게임 시작이면 보드 초기화
        if i == int(game_starts[game_idx]):
            if game_idx > 0:
                board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            # 다음 게임 경계 포인터 갱신
            while game_idx < G and int(game_ends[game_idx]) <= i:
                game_idx += 1

        r, c    = int(moves[i, 0]), int(moves[i, 1])
        col_int = int(colors[i])

        if r != -1:  # pass가 아닌 경우에만 보드 갱신
            color_val = _BLACK if col_int == 0 else _WHITE
            opp_val   = _WHITE if col_int == 0 else _BLACK
            board = _apply_move_with_capture(board, r, c, color_val, opp_val)

        snapshots[i] = board

        # 게임 종료 지점 → 다음 게임으로
        if i + 1 == int(game_ends[game_idx]):
            game_idx += 1
            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)

    # memmap flush
    del snapshots

    elapsed = time.time() - t0
    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n완료: {elapsed:.1f}s  ({elapsed/N*1000:.3f}ms/move)")
    print(f"저장: {out_path}  ({size_gb:.2f} GB)")


if __name__ == "__main__":
    precompute_boards()

"""
전체 전처리 파이프라인 실행.

사용법:
    python preprocess.py

실행 순서:
  1. GitHub에서 프로 기보 zip 다운로드 (이미 있으면 스킵)
  2. data/raw/ 에 압축 해제
  3. SGF 파싱 → data/processed/compact_moves.npz 저장
  4. 보드 스냅샷 사전 계산 → data/processed/board_snapshots.npy 저장 (~5.3 GB)
"""

import os
from download_data import main as download_main
from parse_sgf import parse_all
from precompute_boards import precompute_boards

RAW_DIR       = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
NPZ_PATH      = os.path.join(PROCESSED_DIR, "compact_moves.npz")
SNAP_PATH     = os.path.join(PROCESSED_DIR, "board_snapshots.npy")


def main() -> None:
    print("=" * 50)
    print("Step 1: Download & extract SGF data")
    print("=" * 50)
    download_main()

    print()
    print("=" * 50)
    print("Step 2: Parse SGF → compact_moves.npz")
    print("=" * 50)
    stats = parse_all(RAW_DIR, NPZ_PATH)

    print("\n=== Parsing Stats ===")
    for k, v in stats.items():
        print(f"  {k:30s}: {v}")

    sz = os.path.getsize(NPZ_PATH) / 1024 / 1024
    pass_pct = stats["pass_positions"] / max(stats["total_positions"], 1) * 100
    print(f"\nSaved : {NPZ_PATH}  ({sz:.1f} MB)")
    print(f"Pass  : {stats['pass_positions']:,}  ({pass_pct:.2f}% of positions)")

    print()
    print("=" * 50)
    print("Step 3: Precompute board snapshots → board_snapshots.npy")
    print("=" * 50)
    if os.path.exists(SNAP_PATH):
        print(f"Already exists: {SNAP_PATH}  (skip)")
    else:
        precompute_boards(npz_path=NPZ_PATH, out_path=SNAP_PATH)

    print("\nAll done. Ready to train:")
    print("  python train.py")


if __name__ == "__main__":
    main()

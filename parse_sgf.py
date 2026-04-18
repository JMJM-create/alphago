"""
SGF txt 파일들을 파싱해 compact_moves.npz로 저장.

각 .txt 파일은 한 줄 = SGF 1게임 형식 (yenw/computer-go-dataset Professional).

출력: data/processed/compact_moves.npz
  moves     : (N, 2)   int8   - [row, col], pass면 [-1, -1]
  colors    : (N,)     int8   - 0=흑(b), 1=백(w)
  game_ends : (G,)     int32  - 각 게임의 마지막 포지션 인덱스 + 1 (exclusive end)
  stats     : dict     - 파싱 통계 (npz에 포함)

온더플라이 방식: 특징 평면(17채널)은 학습 시 실시간으로 계산.
"""

import os
import numpy as np
import sgfmill.sgf
import sgfmill.boards
from tqdm import tqdm

BOARD_SIZE = 19
PASS_COORD = np.array([-1, -1], dtype=np.int8)


def _parse_winner(re_str: str) -> int:
    """
    SGF RE 프로퍼티 문자열을 파싱해 승자를 반환.

    반환:
        0  → 흑(B) 승
        1  → 백(W) 승
        -1 → 불명 (무효, 시간패 이외 판단 불가 등)
    """
    if not re_str:
        return -1
    re_str = re_str.strip().upper()
    if re_str.startswith("B+"):
        return 0
    if re_str.startswith("W+"):
        return 1
    return -1


def parse_game(sgf_bytes: bytes):
    """
    SGF 바이트 1게임 파싱.

    반환:
        moves   : list of (row, col) or None(pass)
        colors  : list of 0(흑) or 1(백)
        winner  : 0(흑), 1(백), -1(불명)
        skip_reason : None이면 성공, 문자열이면 skip 이유

    핸디캡 게임(AB/AW setup stones)은 skip.
    """
    try:
        game = sgfmill.sgf.Sgf_game.from_bytes(sgf_bytes)
    except Exception:
        return None, None, -1, "parse_error"

    if game.get_size() != BOARD_SIZE:
        return None, None, -1, "not_19x19"

    root = game.get_root()

    # 핸디캡 게임 감지: 루트 노드에 AB 또는 AW 프로퍼티 존재
    try:
        if root.get("AB") or root.get("AW"):
            return None, None, -1, "handicap"
    except KeyError:
        pass

    # RE 프로퍼티에서 승자 추출
    try:
        re_val = root.get("RE")
        winner = _parse_winner(re_val)
    except KeyError:
        winner = -1

    board = sgfmill.boards.Board(BOARD_SIZE)
    moves = []
    colors = []

    try:
        main_sequence = game.get_main_sequence()
        for node in main_sequence[1:]:
            color, move = node.get_move()
            if color is None:
                continue  # 수가 없는 노드 (주석 노드 등)

            color_int = 0 if color == "b" else 1

            if move is None:
                # pass 수
                moves.append(None)
                colors.append(color_int)
            else:
                row, col = move
                try:
                    board.play(row, col, color)
                except Exception:
                    return None, None, -1, "illegal_move"
                moves.append((row, col))
                colors.append(color_int)

    except Exception:
        return None, None, -1, "replay_error"

    if not moves:
        return None, None, -1, "empty_game"

    return moves, colors, winner, None


def parse_all(raw_dir: str, out_path: str) -> dict:
    """
    raw_dir의 모든 .txt 파일을 파싱해 compact_moves.npz 저장.
    파싱 통계 dict 반환.
    """
    txt_files = sorted([
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.lower().endswith(".txt")
    ])
    if not txt_files:
        raise FileNotFoundError(f"No .txt files in {raw_dir}")

    # 전체 줄 수 카운트
    total_lines = 0
    for path in txt_files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            total_lines += sum(1 for _ in f)

    all_moves   = []   # list of int8 [row, col]
    all_colors  = []   # list of int8
    game_ends   = []   # list of int32
    game_winners = []  # list of int8: 0=흑승, 1=백승, -1=불명

    stats = {
        "total": 0,
        "success": 0,
        "skip_parse_error": 0,
        "skip_not_19x19": 0,
        "skip_handicap": 0,
        "skip_illegal_move": 0,
        "skip_replay_error": 0,
        "skip_empty_game": 0,
        "total_positions": 0,
        "pass_positions": 0,
        "winner_known": 0,
        "winner_unknown": 0,
    }

    pos_idx = 0

    with tqdm(total=total_lines, desc="Parsing SGF") as bar:
        for path in txt_files:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    bar.update(1)
                    if not line:
                        continue

                    stats["total"] += 1
                    moves, colors, winner, reason = parse_game(line.encode("utf-8"))

                    if reason is not None:
                        stats[f"skip_{reason}"] += 1
                        continue

                    stats["success"] += 1
                    if winner == -1:
                        stats["winner_unknown"] += 1
                    else:
                        stats["winner_known"] += 1

                    for mv, col in zip(moves, colors):
                        if mv is None:
                            all_moves.append([-1, -1])
                            stats["pass_positions"] += 1
                        else:
                            all_moves.append([mv[0], mv[1]])
                        all_colors.append(col)
                        pos_idx += 1

                    game_ends.append(pos_idx)
                    game_winners.append(winner)

    stats["total_positions"] = pos_idx

    moves_arr    = np.array(all_moves,    dtype=np.int8)
    colors_arr   = np.array(all_colors,   dtype=np.int8)
    ends_arr     = np.array(game_ends,    dtype=np.int32)
    winners_arr  = np.array(game_winners, dtype=np.int8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        moves=moves_arr,
        colors=colors_arr,
        game_ends=ends_arr,
        game_winners=winners_arr,
    )

    return stats


if __name__ == "__main__":
    raw_dir  = os.path.join("data", "raw")
    out_path = os.path.join("data", "processed", "compact_moves.npz")
    stats = parse_all(raw_dir, out_path)

    print("\n=== Parsing Stats ===")
    for k, v in stats.items():
        print(f"  {k:30s}: {v}")
    sz = os.path.getsize(out_path) / 1024 / 1024
    print(f"\nSaved: {out_path}  ({sz:.1f} MB)")

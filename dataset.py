"""
PyTorch Dataset: compact_moves.npz에서 온더플라이로 17채널 특징 계산.

AlphaZero 스펙 (Table S1):
  채널  0~ 7: 현재 플레이어(P1) 돌 위치, t~t-7
  채널  8~15: 상대 플레이어(P2) 돌 위치, t~t-7
  채널    16: 현재 플레이어 색 (흑=1.0, 백=0.0 전체 평면)

Labels: 0~360 (보드 위치)
  pass 포지션(34개)은 학습에서 제외.

보드 내부 표현:
  0 = 빈칸, 1 = 흑(b), 2 = 백(w)
"""

import os
import random
import time
from collections import deque
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch
from torch.utils.data import Dataset

BOARD_SIZE   = 19
HISTORY_LEN  = 8
NUM_CHANNELS = HISTORY_LEN * 2 + 1  # 17

# 8방향 대칭의 역변환 인덱스
# - 순수 회전: 1↔3 (90°↔270°), 0,2는 자기 자신
# - 반사 포함(sym 4~7): 모두 자기 자신이 역변환
#   증명: T_(flip+rot_k) 두 번 적용 = identity (D4 군 관계)
_SYM_INVERSE = [0, 3, 2, 1, 4, 5, 6, 7]

# 보드 내 돌 값
_BLACK = 1
_WHITE = 2


# ── 따냄(Capture) 로직 ────────────────────────────────────

def _neighbors(r: int, c: int):
    """(r,c)의 상하좌우 유효 좌표 생성."""
    if r > 0:            yield r - 1, c
    if r < BOARD_SIZE-1: yield r + 1, c
    if c > 0:            yield r, c - 1
    if c < BOARD_SIZE-1: yield r, c + 1


def _find_group(board: np.ndarray, r: int, c: int):
    """
    (r,c)에서 시작해 같은 색 연결 그룹과 그 활로(빈칸 인접) 집합 반환.

    반환: (group: list[(r,c)], liberties: set[(r,c)])
    """
    color = board[r, c]
    group = []
    liberties = set()
    visited = set()
    stack = [(r, c)]
    while stack:
        cr, cc = stack.pop()
        if (cr, cc) in visited:
            continue
        visited.add((cr, cc))
        if board[cr, cc] == color:
            group.append((cr, cc))
            for nr, nc in _neighbors(cr, cc):
                if (nr, nc) not in visited:
                    stack.append((nr, nc))
        elif board[cr, cc] == 0:
            liberties.add((cr, cc))
    return group, liberties


def _apply_move_with_capture(
    board: np.ndarray, r: int, c: int, color_val: int, opp_val: int
) -> np.ndarray:
    """
    (r,c)에 color_val 돌을 놓고 따냄 처리 후 새 보드 반환.

    1. 돌 배치
    2. 인접한 상대 그룹 중 활로 0인 것 제거
    (자살수는 parse_sgf.py에서 sgfmill이 이미 걸러냈으므로 별도 처리 불필요)
    """
    board = board.copy()
    board[r, c] = color_val
    for nr, nc in _neighbors(r, c):
        if board[nr, nc] == opp_val:
            group, libs = _find_group(board, nr, nc)
            if not libs:
                for gr, gc in group:
                    board[gr, gc] = 0
    return board


# ── 보드 <→ sgfmill 변환 헬퍼 (inference.py 공유용) ──────

def board_from_sgfmill(sgfmill_board) -> np.ndarray:
    """
    sgfmill.boards.Board → (19,19) int8 numpy 배열 변환.
    0=빈칸, 1=흑(b), 2=백(w)
    """
    arr = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            stone = sgfmill_board.get(r, c)
            if stone == "b":
                arr[r, c] = _BLACK
            elif stone == "w":
                arr[r, c] = _WHITE
    return arr


def features_from_board_history(
    board_history_np: list,
    current_color: str,
) -> np.ndarray:
    """
    numpy 보드 히스토리로부터 17채널 특징 배열 생성.
    build_features()와 동일한 채널 레이아웃을 사용한다.

    Parameters
    ----------
    board_history_np : list of np.ndarray (shape 19×19, int8)
        인덱스 0 = 가장 최근 보드, 인덱스 k = t-k 시점 보드.
        최대 HISTORY_LEN(8)개까지만 사용; 더 많아도 무방.
    current_color : 'b' or 'w'
        이번에 착수할 플레이어 색.

    Returns
    -------
    features : np.ndarray, shape (17, 19, 19), dtype float32
    """
    p1_val = _BLACK if current_color == "b" else _WHITE
    p2_val = _WHITE if current_color == "b" else _BLACK

    features = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    hist_len = min(len(board_history_np), HISTORY_LEN)

    for i in range(hist_len):
        snap = board_history_np[i]  # i=0이 가장 최근 (t)
        features[i]               = (snap == p1_val).astype(np.float32)
        features[HISTORY_LEN + i] = (snap == p2_val).astype(np.float32)

    # 채널 16: 현재 플레이어 색
    features[16] = 1.0 if current_color == "b" else 0.0
    return features


# ── 대칭 변환 ─────────────────────────────────────────────

def _apply_sym(board_snap: np.ndarray, sym: int) -> np.ndarray:
    """(19,19) 보드 스냅샷에 대칭 변환 적용 (시계 방향 회전).
    
    _transform_coord와 일치하도록 시계 방향(k=3) 사용.
    np.rot90 기본(k=1)은 반시계 방향이라 좌표 변환과 불일치함.
    """
    if sym >= 4:
        board_snap = np.fliplr(board_snap)
        sym -= 4
    for _ in range(sym):
        board_snap = np.rot90(board_snap, k=3)  # 시계 방향 90°
    return board_snap


def _transform_coord(row: int, col: int, sym: int) -> tuple:
    """(row, col) 좌표를 대칭 변환."""
    S = BOARD_SIZE - 1
    if sym >= 4:
        col = S - col
        sym -= 4
    for _ in range(sym):
        row, col = col, S - row
    return row, col


def build_features(
    moves: np.ndarray,
    colors: np.ndarray,
    game_start: int,
    pos_idx: int,
    sym: int = 0,
) -> tuple:
    """
    게임의 [game_start, pos_idx] 구간을 리플레이해
    pos_idx 시점의 (features, label) 반환.

    moves  : 전체 moves 배열 (N, 2)
    colors : 전체 colors 배열 (N,)
    게임 내 수 번호: move_num = pos_idx - game_start
    """
    move_num = pos_idx - game_start  # 0-indexed, 이 수를 두기 직전 상태

    # 보드 히스토리: deque[np.ndarray(19,19, dtype=int8)]
    # 값: 0=빈칸, 1=흑, 2=백
    board_history = deque(maxlen=HISTORY_LEN)

    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)

    for step in range(move_num):
        idx = game_start + step
        r, c = int(moves[idx, 0]), int(moves[idx, 1])
        col_int = int(colors[idx])
        if r != -1:  # pass가 아니면 보드 갱신 (따냄 포함)
            color_val = _BLACK if col_int == 0 else _WHITE
            opp_val   = _WHITE if col_int == 0 else _BLACK
            board = _apply_move_with_capture(board, r, c, color_val, opp_val)
        # 착수 후 스냅샷 저장 (board는 이미 copy된 새 배열)
        board_history.append(board)

    # 현재 수의 색
    current_color_int = int(colors[pos_idx])  # 0=흑, 1=백
    p1_stone = 1 if current_color_int == 0 else 2  # P1 돌 값
    p2_stone = 3 - p1_stone                         # P2 돌 값

    # 17채널 특징 생성
    features = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    for i, snap in enumerate(reversed(board_history)):
        # i=0이 가장 최근 (t), i=7이 가장 오래된 (t-7)
        if sym:
            snap_t = _apply_sym(snap.copy(), sym)
        else:
            snap_t = snap

        features[i]              = (snap_t == p1_stone).astype(np.float32)
        features[HISTORY_LEN + i] = (snap_t == p2_stone).astype(np.float32)

    # 채널 16: 현재 플레이어 색
    features[16] = float(current_color_int == 0)  # 흑이면 1.0

    # 레이블 (pass는 GoDataset에서 미리 필터링됨)
    r_label, c_label = int(moves[pos_idx, 0]), int(moves[pos_idx, 1])
    if sym:
        r_label, c_label = _transform_coord(r_label, c_label, sym)
    label = r_label * BOARD_SIZE + c_label

    return features, label


SNAP_PATH = os.path.join("data", "processed", "board_snapshots.npy")

# ── SharedMemory 헬퍼 ─────────────────────────────────────
# 메인 프로세스에서 한 번 5.3GB를 RAM에 올리고, 워커들은
# 이름(shm_name)으로 같은 메모리 영역을 참조한다.
# 피클 없음, 복사 없음, 순수 RAM 접근.

_active_shm: SharedMemory = None  # 메인 프로세스에서 살아있어야 함


def load_snapshots_to_shm(snap_path: str = SNAP_PATH, N: int = None) -> str:
    """
    board_snapshots.npy를 SharedMemory에 로드하고 shm_name 반환.
    반환된 이름을 GoDataset(shm_name=...) 에 전달한다.

    **메인 프로세스에서 DataLoader 생성 전에 한 번만 호출.**
    프로그램 종료 시 cleanup_shm()으로 해제.
    """
    global _active_shm
    if _active_shm is not None:
        return _active_shm.name  # 이미 로드됨

    if N is None:
        data = np.load(snap_path.replace("board_snapshots.npy", "compact_moves.npz"))
        N = len(data["moves"])

    shape = (N, BOARD_SIZE, BOARD_SIZE)
    nbytes = N * BOARD_SIZE * BOARD_SIZE  # int8 → 1 byte per element

    print(f"[SharedMemory] Loading {snap_path} → RAM ({nbytes/1024**3:.2f} GB)...",
          flush=True)
    t0 = time.time()

    mm  = np.memmap(snap_path, dtype="int8", mode="r", shape=shape)
    shm = SharedMemory(create=True, size=nbytes)
    arr = np.ndarray(shape, dtype="int8", buffer=shm.buf)
    np.copyto(arr, mm)
    del mm

    _active_shm = shm
    print(f"[SharedMemory] Done in {time.time()-t0:.1f}s  (name={shm.name})",
          flush=True)
    return shm.name


def cleanup_shm() -> None:
    """SharedMemory 해제. 프로그램 종료 전 또는 atexit 으로 호출."""
    global _active_shm
    if _active_shm is not None:
        _active_shm.close()
        _active_shm.unlink()
        _active_shm = None


class GoDataset(Dataset):
    """
    compact_moves.npz + board_snapshots.npy로부터 17채널 특징을 생성하는 Dataset.

    board_snapshots.npy는 np.memmap으로 열려 OS 페이지 캐시를 통해
    O(1) 랜덤 접근이 가능하다. on-the-fly replay 루프 없음.

    augment=True 이면 매 호출마다 8방향 중 랜덤 1방향 적용.
    """

    def __init__(
        self,
        npz_path: str,
        snap_path: str = SNAP_PATH,
        augment: bool = True,
        indices=None,
        preload: bool = False,
        shm_name: str = None,
    ):
        data = np.load(npz_path)
        self.moves      = data["moves"]       # (N, 2) int8
        self.colors     = data["colors"]      # (N,)   int8
        self.game_ends  = data["game_ends"]   # (G,)   int32
        # game_winners: (G,) int8 — 0=흑승, 1=백승, -1=불명
        # 구버전 NPZ 호환: game_winners 없으면 전부 -1(불명)으로 초기화
        if "game_winners" in data:
            self.game_winners = data["game_winners"]  # (G,) int8
        else:
            self.game_winners = np.full(len(data["game_ends"]), -1, dtype=np.int8)
        self.augment    = augment

        N = len(self.moves)
        self._snap_shape = (N, BOARD_SIZE, BOARD_SIZE)

        # board_snapshots — 3가지 접근 모드 (우선순위 순):
        #  1. shm_name 전달 → SharedMemory 연결 (최고 속도, Windows 권장)
        #  2. preload=True  → 메인 프로세스에서 RAM에 전체 로드 (단일 프로세스용)
        #  3. fallback      → memmap (지연 초기화, num_workers=0 전용)
        self._shm_name  = shm_name
        self._snap_path = snap_path
        self._preload   = preload

        if shm_name is not None:
            self._use_snap = True
            self.snapshots = None  # 워커에서 _open_snapshots() 로 연결
        elif os.path.exists(snap_path):
            self._use_snap = True
            self.snapshots = None
        else:
            print(
                f"[GoDataset] WARNING: {snap_path} not found.\n"
                "  On-the-fly replay fallback (slow). Run precompute_boards.py first."
            )
            self._use_snap = False
            self.snapshots = None

        # game_starts[i]: i번째 게임의 첫 포지션 인덱스
        self.game_starts = np.empty_like(self.game_ends)
        self.game_starts[0] = 0
        self.game_starts[1:] = self.game_ends[:-1]

        # pass 포지션(row==-1) 제외
        all_idx   = np.arange(N, dtype=np.int32)
        valid     = self.moves[:, 0] != -1
        valid_idx = all_idx[valid]

        if indices is not None:
            mask = valid[np.array(indices, dtype=np.int32)]
            self._indices = np.array(indices, dtype=np.int32)[mask]
        else:
            self._indices = valid_idx

    def __len__(self):
        return len(self._indices)

    def _open_snapshots(self) -> None:
        """
        DataLoader 워커(또는 메인 프로세스)에서 __getitem__ 첫 호출 시 실행.

        우선순위:
          1. shm_name → SharedMemory 연결 (O(1) RAM, 워커 간 공유)
          2. preload  → memmap → ndarray 복사 (단일 프로세스 고속)
          3. fallback → memmap (지연 페이지 폴트)
        """
        if self._shm_name is not None:
            shm = SharedMemory(name=self._shm_name)
            self.snapshots = np.ndarray(
                self._snap_shape, dtype="int8", buffer=shm.buf
            )
            self._shm = shm  # GC 방지용 참조 유지
        elif self._preload:
            mm = np.memmap(self._snap_path, dtype="int8", mode="r",
                           shape=self._snap_shape)
            self.snapshots = np.array(mm)
            del mm
        else:
            self.snapshots = np.memmap(self._snap_path, dtype="int8", mode="r",
                                       shape=self._snap_shape)

    def __getitem__(self, idx):
        # 지연 초기화: 이 워커에서 처음 호출될 때만 파일을 연다
        if self._use_snap and self.snapshots is None:
            self._open_snapshots()

        pos_idx    = int(self._indices[idx])
        game_idx   = int(np.searchsorted(self.game_ends, pos_idx, side="right"))
        game_start = int(self.game_starts[game_idx])
        sym        = random.randint(0, 7) if self.augment else 0

        if self._use_snap:
            features, label = self._features_from_snap(pos_idx, game_start, sym)
        else:
            features, label = build_features(
                self.moves, self.colors, game_start, pos_idx, sym
            )

        # value_target: 현재 플레이어 관점의 게임 결과
        #   +1.0 = 현재 플레이어 승, -1.0 = 패, 0.0 = 불명
        gw = int(self.game_winners[game_idx])
        if gw == -1:
            value_target = np.float32(0.0)
        elif gw == int(self.colors[pos_idx]):
            value_target = np.float32(1.0)
        else:
            value_target = np.float32(-1.0)

        return torch.from_numpy(features), label, value_target

    def _features_from_snap(self, pos_idx: int, game_start: int, sym: int):
        """
        board_snapshots memmap에서 최대 8개 스냅샷을 슬라이싱하여
        17채널 features와 label 반환.

        board_snapshots[i] = 착수 i 직후의 보드 상태
        pos_idx 시점의 특징 = pos_idx 직전 보드 상태들
          → snapshots[pos_idx-1], snapshots[pos_idx-2], ..., snapshots[pos_idx-8]
          (단, game_start 미만으로 내려가지 않음)
        """
        current_color_int = int(self.colors[pos_idx])
        p1_stone = _BLACK if current_color_int == 0 else _WHITE
        p2_stone = _WHITE if current_color_int == 0 else _BLACK

        features = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

        for i in range(HISTORY_LEN):
            s = pos_idx - 1 - i
            if s < game_start:
                break
            snap = np.array(self.snapshots[s], dtype=np.int8)  # memmap → numpy copy
            if sym:
                snap = _apply_sym(snap, sym)
            features[i]               = (snap == p1_stone).astype(np.float32)
            features[HISTORY_LEN + i] = (snap == p2_stone).astype(np.float32)

        features[16] = float(current_color_int == 0)

        r_label, c_label = int(self.moves[pos_idx, 0]), int(self.moves[pos_idx, 1])
        if sym:
            r_label, c_label = _transform_coord(r_label, c_label, sym)
        label = r_label * BOARD_SIZE + c_label

        return features, label

    @staticmethod
    def train_val_split(npz_path: str, val_ratio: float = 0.1, seed: int = 42):
        """게임 단위로 train/val 분리 (포지션 단위 섞기 방지)."""
        data = np.load(npz_path)
        game_ends   = data["game_ends"]
        num_games   = len(game_ends)
        game_starts = np.empty_like(game_ends)
        game_starts[0] = 0
        game_starts[1:] = game_ends[:-1]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(num_games)
        val_cut = int(num_games * val_ratio)
        val_games   = perm[:val_cut]
        train_games = perm[val_cut:]

        def games_to_indices(game_ids):
            idx_list = []
            for g in game_ids:
                s = int(game_starts[g])
                e = int(game_ends[g])
                idx_list.extend(range(s, e))
            return idx_list

        train_idx = games_to_indices(train_games)
        val_idx   = games_to_indices(val_games)
        return train_idx, val_idx


if __name__ == "__main__":
    import time
    npz = os.path.join("data", "processed", "compact_moves.npz")
    import os
    ds = GoDataset(npz, augment=True)
    print(f"Dataset size: {len(ds):,}")
    t0 = time.time()
    f, l = ds[0]
    print(f"features shape : {f.shape}  label: {l}")
    print(f"First item time: {time.time()-t0:.3f}s")

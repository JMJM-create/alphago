"""
학습된 PolicyValueNet으로 바둑 착수 추론 및 국면 평가.

불법 착수 마스킹 포함 (Ko 규칙 포함 sgfmill 활용).

특징 생성은 dataset.py의 board_from_sgfmill + features_from_board_history를
그대로 사용하므로 train/inference 불일치 없음.

사용 예시:
    from inference import GoBot
    bot = GoBot("checkpoints/best.pth")
    move = bot.select_move(board, current_color)
    v    = bot.evaluate(board, board_history, current_color)  # [-1, +1]
"""

import os
import numpy as np
import torch
import sgfmill.boards

from dataset import (
    BOARD_SIZE,
    board_from_sgfmill,
    features_from_board_history,
)
from model import PolicyValueNet

PASS_MOVE = None   # pass 착수를 나타내는 sentinel


class GoBot:
    """
    학습된 PolicyValueNet을 이용한 바둑 봇.

    Parameters
    ----------
    ckpt_path : str
        체크포인트 파일 경로 (checkpoints/best.pth)
    device : str | None
        'cuda' / 'cpu' / None (자동 선택)
    temperature : float
        0이면 greedy (argmax), 양수면 확률 샘플링 (다양성)
    """

    def __init__(self, ckpt_path: str, device=None, temperature: float = 0.0):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.temperature = temperature

        self.model = PolicyValueNet().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        val_acc = ckpt.get("val_acc")
        acc_str = f"{val_acc:.4f}" if val_acc is not None else "?"
        print(f"Loaded PolicyValueNet from {ckpt_path}  (val_acc={acc_str})")

    def get_legal_mask(self, board: sgfmill.boards.Board, color: str) -> np.ndarray:
        """
        현재 보드에서 color의 합법 착수 위치를 361 크기 mask로 반환.
        Ko 규칙 및 자살수 포함 (sgfmill이 처리).
        """
        mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                if board.get(row, col) is not None:
                    continue
                test_board = board.copy()
                try:
                    test_board.play(row, col, color)
                    mask[row * BOARD_SIZE + col] = 1.0
                except Exception:
                    pass
        return mask

    def _make_features(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
    ) -> np.ndarray:
        np_history = [board_from_sgfmill(b) for b in board_history]
        return features_from_board_history(np_history, current_color)

    def _forward(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
    ):
        """
        내부 공용 forward: (log_probs (361,), value scalar) 반환.
        """
        features = self._make_features(board, board_history, current_color)
        x = torch.from_numpy(features).unsqueeze(0).to(self.device)

        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                log_probs, value = self.model(x)

        probs_np = torch.exp(log_probs).squeeze(0).cpu().numpy()   # (361,)
        value_sc = value.squeeze().item()                            # scalar [-1,+1]
        return probs_np, value_sc

    @torch.no_grad()
    def policy_and_value(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
        legal_mask: np.ndarray = None,
    ):
        """
        Policy 확률 분포 + Value를 단일 forward로 동시 반환.
        MCTS expansion에서 사용 (forward 2회 → 1회로 단축).

        Returns
        -------
        probs_np : np.ndarray (361,) — 합법 착수 마스킹된 정규화 확률
        value_sc : float            — 현재 플레이어 관점 [-1, +1]
        """
        if board_history is None:
            board_history = [board]

        probs_np, value_sc = self._forward(board, board_history, current_color)

        if legal_mask is None:
            legal_mask = self.get_legal_mask(board, current_color)
        probs_np = probs_np * legal_mask

        total = probs_np.sum()
        if total > 1e-9:
            probs_np /= total
        return probs_np, value_sc

    @torch.no_grad()
    def evaluate(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
    ) -> float:
        """
        현재 국면의 value 추정 [-1, +1] 반환.
        +1.0 = 현재 플레이어 승리 예상.
        """
        if board_history is None:
            board_history = [board]
        _, value_sc = self._forward(board, board_history, current_color)
        return value_sc

    @torch.no_grad()
    def policy_probs(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
        legal_mask: np.ndarray = None,
    ) -> np.ndarray:
        """
        합법 착수 마스킹된 policy 확률 분포 (361,) 반환.
        """
        probs_np, _ = self.policy_and_value(board, board_history, current_color, legal_mask)
        return probs_np

    @torch.no_grad()
    def select_move(
        self,
        board: sgfmill.boards.Board,
        current_color: str,
        board_history: list = None,
    ):
        """
        착수 위치 반환. 합법 착수가 없으면 PASS_MOVE(None) 반환.

        Parameters
        ----------
        board         : 현재 보드 (sgfmill.boards.Board)
        current_color : 'b' or 'w'
        board_history : [가장최근, ..., 7수전] Board 리스트

        Returns
        -------
        (row, col) or None (pass)
        """
        if board_history is None:
            board_history = [board]

        probs = self.policy_probs(board, board_history, current_color)

        if probs.sum() < 1e-9:
            return PASS_MOVE

        if self.temperature <= 0.0:
            move_idx = int(np.argmax(probs))
        else:
            log_p = np.log(probs + 1e-9) / self.temperature
            log_p -= log_p.max()
            p_temp = np.exp(log_p)
            p_temp /= p_temp.sum()
            move_idx = int(np.random.choice(len(p_temp), p=p_temp))

        row = move_idx // BOARD_SIZE
        col = move_idx % BOARD_SIZE
        return row, col

    def top_k_moves(
        self,
        board: sgfmill.boards.Board,
        current_color: str,
        board_history: list = None,
        k: int = 5,
    ) -> list:
        """
        합법 착수 중 상위 k개 반환: [(prob, row, col), ...]
        """
        if board_history is None:
            board_history = [board]

        probs = self.policy_probs(board, board_history, current_color)

        if probs.sum() < 1e-9:
            return []

        top_k_idx = np.argsort(probs)[::-1][:k]
        return [(float(probs[i]), i // BOARD_SIZE, i % BOARD_SIZE) for i in top_k_idx]


if __name__ == "__main__":
    ckpt = os.path.join("checkpoints", "best.pth")
    if not os.path.exists(ckpt):
        print(f"Checkpoint not found: {ckpt}")
        print("Run train.py first.")
    else:
        bot   = GoBot(ckpt, temperature=0.0)
        board = sgfmill.boards.Board(BOARD_SIZE)
        move  = bot.select_move(board, "b")
        print(f"Bot first move: {move}")
        val   = bot.evaluate(board, [board], "b")
        print(f"Value estimate: {val:.4f}  (0.0 if winner info unknown)")
        top5  = bot.top_k_moves(board, "b", k=5)
        print("Top-5 moves:")
        for prob, r, c in top5:
            print(f"  ({r},{c})  {prob:.4f}")

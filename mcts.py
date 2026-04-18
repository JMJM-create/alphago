"""
Monte Carlo Tree Search (AlphaGo Zero 스타일).

Value Network + Policy Network를 이용해 rollout 없이 탐색.

UCB 공식:
    UCB(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))

1회 시뮬레이션:
  1. Selection  — 리프 노드까지 UCB 최대 자식 선택
  2. Expansion  — PolicyNet forward → 합법 착수별 prior P(s,a)
  3. Evaluation — ValueNet forward → V(s) ∈ [-1, +1]
  4. Backprop   — 경로상 모든 노드 W, N 업데이트 (색 반전 주의)

사용 예시:
    from mcts import MCTS
    from inference import GoBot

    bot  = GoBot("checkpoints/best.pth")
    mcts = MCTS(bot, num_simulations=200, c_puct=1.5)
    move = mcts.get_move(board, board_history, current_color)
"""

import math
import copy
import numpy as np
import sgfmill.boards

from dataset import BOARD_SIZE

PASS_MOVE = None


# ── 합법 착수 생성 (빠른 버전) ────────────────────────────
def _get_legal_moves(board: sgfmill.boards.Board, color: str) -> list:
    """
    합법 착수 (row, col) 리스트 반환.
    빈 칸에 돌을 놓아보고 sgfmill이 예외를 던지면 불법.
    """
    moves = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board.get(row, col) is not None:
                continue
            test = board.copy()
            try:
                test.play(row, col, color)
                moves.append((row, col))
            except Exception:
                pass
    return moves


def _apply_move(board: sgfmill.boards.Board, move, color: str) -> sgfmill.boards.Board:
    """
    move = (row, col) 또는 None(pass).
    새 Board 반환 (원본 불변).
    """
    new_board = board.copy()
    if move is not None:
        new_board.play(move[0], move[1], color)
    return new_board


def _opponent(color: str) -> str:
    return "w" if color == "b" else "b"


# ── MCTSNode ──────────────────────────────────────────────

class MCTSNode:
    """
    MCTS 트리의 노드.

    Attributes
    ----------
    board         : 이 노드의 바둑판 상태
    color         : 이 노드에서 착수할 플레이어 색 ('b' or 'w')
    board_history : 최근 8수 히스토리 (가장 최근이 [0])
    parent        : 부모 노드 (root면 None)
    move          : 부모 → 이 노드로 오는 착수 (row,col) or None
    prior         : P(s,a) — 부모 PolicyNet이 부여한 사전 확률
    children      : {move: MCTSNode}
    W             : 누적 value (현재 플레이어 관점)
    N             : 방문 횟수
    """

    __slots__ = [
        "board", "color", "board_history",
        "parent", "move", "prior",
        "children", "W", "N", "_is_expanded",
    ]

    def __init__(
        self,
        board: sgfmill.boards.Board,
        color: str,
        board_history: list,
        parent=None,
        move=None,
        prior: float = 0.0,
    ):
        self.board         = board
        self.color         = color
        self.board_history = board_history   # list, index 0 = 가장 최근
        self.parent        = parent
        self.move          = move
        self.prior         = prior
        self.children      = {}
        self.W             = 0.0
        self.N             = 0
        self._is_expanded  = False

    @property
    def Q(self) -> float:
        """평균 value. 미방문 노드는 0."""
        return self.W / self.N if self.N > 0 else 0.0

    def ucb(self, c_puct: float, parent_N: int) -> float:
        """
        UCB 점수.
        각 노드의 Q는 그 노드의 현재 플레이어 관점이므로,
        부모가 자식을 선택할 때는 -child.Q (부모 관점으로 변환) 사용.
        """
        return -self.Q + c_puct * self.prior * math.sqrt(parent_N + 1) / (1 + self.N)

    def best_child(self, c_puct: float) -> "MCTSNode":
        """UCB 최대 자식 선택."""
        parent_N = self.N
        return max(
            self.children.values(),
            key=lambda child: child.ucb(c_puct, parent_N),
        )

    def is_leaf(self) -> bool:
        return not self._is_expanded


# ── MCTS ─────────────────────────────────────────────────

class MCTS:
    """
    Monte Carlo Tree Search (Policy + Value Network 사용).

    Parameters
    ----------
    bot            : GoBot 인스턴스 (inference.py)
    num_simulations: 착수당 시뮬레이션 횟수
    c_puct         : 탐색-활용 트레이드오프 상수
    dirichlet_alpha: root 노드 Dirichlet 노이즈 α (0이면 비활성)
    dirichlet_eps  : Dirichlet 노이즈 혼합 비율
    """

    def __init__(
        self,
        bot,
        num_simulations: int = 200,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.03,
        dirichlet_eps: float = 0.25,
    ):
        self.bot             = bot
        self.num_simulations = num_simulations
        self.c_puct          = c_puct
        self.dir_alpha       = dirichlet_alpha
        self.dir_eps         = dirichlet_eps

    # ── 1회 시뮬레이션 ────────────────────────────────────

    def _select(self, node: MCTSNode) -> MCTSNode:
        """리프까지 UCB 최대 자식을 따라 내려간다."""
        while not node.is_leaf():
            node = node.best_child(self.c_puct)
        return node

    def _expand_and_evaluate(self, node: MCTSNode) -> float:
        """
        리프 노드를 확장하고 Value Network로 평가.

        반환: value (현재 플레이어 관점, [-1, +1])
        """
        # Policy + Value를 단일 forward로 계산 (속도 2배 향상)
        legal_mask = self.bot.get_legal_mask(node.board, node.color)
        probs, value = self.bot.policy_and_value(
            node.board, node.board_history, node.color, legal_mask
        )

        # 합법 착수별 자식 노드 생성
        legal_moves = [
            (i // BOARD_SIZE, i % BOARD_SIZE)
            for i in range(BOARD_SIZE * BOARD_SIZE)
            if legal_mask[i] > 0
        ]

        for move in legal_moves:
            idx = move[0] * BOARD_SIZE + move[1]
            new_board = _apply_move(node.board, move, node.color)
            # 자식의 history[0]은 자식의 현재 국면(new_board)이어야 함
            new_history = [new_board] + node.board_history[:7]
            child = MCTSNode(
                board         = new_board,
                color         = _opponent(node.color),
                board_history = new_history,
                parent        = node,
                move          = move,
                prior         = float(probs[idx]),
            )
            node.children[move] = child

        # pass도 항상 가능 (착수할 수 없을 경우 대비)
        if PASS_MOVE not in node.children:
            pass_board   = _apply_move(node.board, PASS_MOVE, node.color)
            # pass 후 보드는 변하지 않으므로 현재 보드를 history에 추가
            pass_history = [node.board] + node.board_history[:7]
            node.children[PASS_MOVE] = MCTSNode(
                board         = pass_board,
                color         = _opponent(node.color),
                board_history = pass_history,
                parent        = node,
                move          = PASS_MOVE,
                prior         = 1e-4,   # 매우 작은 사전 확률
            )

        node._is_expanded = True
        return value

    def _backprop(self, node: MCTSNode, value: float) -> None:
        """
        value를 root까지 역전파.
        부모로 올라갈 때마다 색이 바뀌므로 value 부호 반전.
        """
        cur = node
        v   = value
        while cur is not None:
            cur.N += 1
            cur.W += v
            v   = -v       # 상대방 관점으로 전환
            cur = cur.parent

    def _simulate(self, root: MCTSNode) -> None:
        """1회 Selection → Expand → Evaluate → Backprop."""
        leaf  = self._select(root)
        value = self._expand_and_evaluate(leaf)
        self._backprop(leaf, value)

    # ── root Dirichlet 노이즈 ─────────────────────────────

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        """
        root 자식 prior에 Dirichlet 노이즈 추가.
        자기 대국(self-play) 탐색 다양성 확보용.
        """
        if self.dir_alpha <= 0 or not root.children:
            return
        moves  = list(root.children.keys())
        noise  = np.random.dirichlet([self.dir_alpha] * len(moves))
        eps    = self.dir_eps
        for move, eta in zip(moves, noise):
            child = root.children[move]
            child.prior = (1 - eps) * child.prior + eps * eta

    # ── 공개 인터페이스 ───────────────────────────────────

    def get_move(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
        temperature: float = 0.0,
        add_noise: bool = False,
    ):
        """
        MCTS를 실행하고 착수 위치 반환.

        Parameters
        ----------
        board         : 현재 보드 (sgfmill.boards.Board)
        board_history : 히스토리 [가장최근, ..., 7수전]
        current_color : 'b' or 'w'
        temperature   : 0이면 방문 횟수 최대 자식 선택,
                        양수면 방문 횟수 비례 확률 샘플링
        add_noise     : Dirichlet 노이즈 추가 여부 (self-play 전용, 대국 시 False)

        Returns
        -------
        (row, col) or None (pass)
        """
        if board_history is None:
            board_history = [board]

        # root 노드 생성 및 즉시 확장
        root = MCTSNode(
            board         = board,
            color         = current_color,
            board_history = list(board_history),
        )
        self._expand_and_evaluate(root)
        if add_noise:
            self._add_dirichlet_noise(root)

        # 시뮬레이션 반복
        for _ in range(self.num_simulations):
            self._simulate(root)

        # 착수 선택: pass 포함 전체 자식 대상으로 방문 횟수 비교
        if not root.children:
            return PASS_MOVE

        all_moves = list(root.children.keys())
        visit_counts = np.array(
            [root.children[m].N for m in all_moves], dtype=np.float32
        )

        if temperature <= 0.0:
            best_idx = int(np.argmax(visit_counts))
            return all_moves[best_idx]
        else:
            # 방문 횟수^(1/T) 비례 확률 샘플링
            counts_t = visit_counts ** (1.0 / temperature)
            counts_t /= counts_t.sum()
            idx = int(np.random.choice(len(all_moves), p=counts_t))
            return all_moves[idx]

    def get_move_with_stats(
        self,
        board: sgfmill.boards.Board,
        board_history: list,
        current_color: str,
    ) -> dict:
        """
        get_move와 동일하지만 디버그용 통계도 반환.

        반환: {
            "move"        : (row, col) or None,
            "value"       : root value 추정값,
            "top_moves"   : [(visits, prob, row, col), ...] 상위 5개,
        }
        """
        if board_history is None:
            board_history = [board]

        root = MCTSNode(
            board         = board,
            color         = current_color,
            board_history = list(board_history),
        )
        self._expand_and_evaluate(root)
        # get_move_with_stats는 디버그용이므로 노이즈 없이 실행

        for _ in range(self.num_simulations):
            self._simulate(root)

        if not root.children:
            return {"move": PASS_MOVE, "value": root.Q, "top_moves": []}

        total_N = sum(c.N for c in root.children.values())
        sorted_children = sorted(
            root.children.items(),
            key=lambda kv: kv[1].N,
            reverse=True,
        )

        top_moves = []
        for move, child in sorted_children[:5]:
            top_moves.append({
                "move"   : move,
                "visits" : child.N,
                "prob"   : child.N / max(total_N, 1),
                "Q"      : child.Q,
            })

        best_move = sorted_children[0][0]
        return {
            "move"      : best_move,
            "value"     : root.Q,
            "top_moves" : top_moves,
        }

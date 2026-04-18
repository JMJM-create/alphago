"""
AlphaGo 웹 앱 - Flask 서버.

실행:
    pip install flask
    python app.py
브라우저에서 http://localhost:5000 접속

MCTS 강도 조절:
    NUM_SIMULATIONS 값을 올리면 강해지지만 응답이 느려진다.
    CPU 기준 권장: 100~200 (약 3~8초/수)
"""

import threading
from collections import deque

import sgfmill.boards
from flask import Flask, jsonify, render_template, request

from inference import GoBot
from mcts import MCTS

BOARD_SIZE       = 19
CKPT_PATH        = "checkpoints/best.pth"
NUM_SIMULATIONS  = 200   # MCTS 시뮬레이션 횟수 (높을수록 강하지만 느림)
USE_MCTS         = True  # False로 바꾸면 Policy 단독 착수 (빠름)

app = Flask(__name__)

# ── GoBot + MCTS 서버 시작 시 1회 로드 ────────────────────
print(f"Loading model from {CKPT_PATH} ...")
bot = GoBot(CKPT_PATH, device="cpu", temperature=0.0)
mcts_engine = MCTS(bot, num_simulations=NUM_SIMULATIONS, c_puct=1.5)
print(f"Model ready.  MCTS={USE_MCTS}  sims={NUM_SIMULATIONS}")

# ── 게임 상태 (단일 대국) ─────────────────────────────────
class GameState:
    def __init__(self):
        self.reset("b")   # 기본 사람=흑

    def reset(self, player_color: str):
        self.board              = sgfmill.boards.Board(BOARD_SIZE)
        self.history            = deque(maxlen=9)   # board.copy() 저장
        self.history.append(self.board.copy())
        self.player_color       = player_color            # 'b' or 'w'
        self.bot_color          = "w" if player_color == "b" else "b"
        self.current_color      = "b"                     # 흑이 먼저
        self.consecutive_passes = 0
        self.game_over          = False
        self.last_move          = None                    # (row, col) or None

    def to_dict(self):
        """현재 보드 상태를 JSON 직렬화 가능한 dict로."""
        stones = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                s = self.board.get(r, c)
                if s is not None:
                    stones.append({"row": r, "col": c, "color": s})
        return {
            "stones":             stones,
            "current_color":      self.current_color,
            "player_color":       self.player_color,
            "bot_color":          self.bot_color,
            "game_over":          self.game_over,
            "last_move":          list(self.last_move) if self.last_move else None,
            "consecutive_passes": self.consecutive_passes,
        }

    def apply_move(self, row: int, col: int, color: str) -> bool:
        """착수 적용. 성공 시 True, 불법 시 False."""
        try:
            self.board.play(row, col, color)
            self.history.append(self.board.copy())
            self.last_move = (row, col)
            self.consecutive_passes = 0
            return True
        except Exception:
            return False

    def apply_pass(self):
        """패스 처리."""
        self.consecutive_passes += 1
        self.last_move = None
        if self.consecutive_passes >= 2:
            self.game_over = True

    def advance_turn(self):
        self.current_color = "w" if self.current_color == "b" else "b"

    def board_history_list(self) -> list:
        """MCTS/GoBot용: 최근→오래된 순 히스토리 리스트."""
        return list(reversed(list(self.history)))


game     = GameState()
bot_lock = threading.Lock()   # 봇 추론 중 중복 요청 방지


# ── API ───────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", board_size=BOARD_SIZE)


@app.route("/new_game", methods=["POST"])
def new_game():
    data = request.get_json(silent=True) or {}
    player_color = data.get("player_color", "b")
    if player_color not in ("b", "w"):
        player_color = "b"
    game.reset(player_color)
    return jsonify(game.to_dict())


@app.route("/move", methods=["POST"])
def move():
    """사람 착수."""
    if game.game_over:
        return jsonify({"error": "game_over", **game.to_dict()})

    data = request.get_json(silent=True) or {}
    row  = data.get("row")
    col  = data.get("col")

    if row is None or col is None:
        return jsonify({"error": "missing row/col"}), 400

    if game.current_color != game.player_color:
        return jsonify({"error": "not_your_turn", **game.to_dict()})

    if not game.apply_move(int(row), int(col), game.player_color):
        return jsonify({"error": "illegal_move", **game.to_dict()})

    game.advance_turn()
    return jsonify(game.to_dict())


@app.route("/pass_move", methods=["POST"])
def pass_move():
    """사람 패스."""
    if game.game_over:
        return jsonify({"error": "game_over", **game.to_dict()})

    if game.current_color != game.player_color:
        return jsonify({"error": "not_your_turn", **game.to_dict()})

    game.apply_pass()
    if not game.game_over:
        game.advance_turn()
    return jsonify(game.to_dict())


@app.route("/bot_move", methods=["POST"])
def bot_move():
    """봇 착수 (MCTS 또는 Policy 단독)."""
    if game.game_over:
        return jsonify({"error": "game_over", **game.to_dict()})

    if game.current_color != game.bot_color:
        return jsonify({"error": "not_bot_turn", **game.to_dict()})

    with bot_lock:
        history_list = game.board_history_list()

        if USE_MCTS:
            move_result = mcts_engine.get_move(
                game.board,
                history_list,
                game.bot_color,
                temperature=0.0,
            )
        else:
            move_result = bot.select_move(
                game.board,
                game.bot_color,
                board_history=history_list,
            )

    if move_result is None:
        # 봇 패스
        game.apply_pass()
        if not game.game_over:
            game.advance_turn()
    else:
        row, col = move_result
        if not game.apply_move(row, col, game.bot_color):
            # 봇이 불법 착수를 냈을 때(안전망) → 패스로 처리
            game.apply_pass()
            if not game.game_over:
                game.advance_turn()
        else:
            game.advance_turn()

    return jsonify(game.to_dict())


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)

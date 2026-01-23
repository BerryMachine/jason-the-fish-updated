import chess
# from zander import JasonTheFish
from zanderTT import JasonTheFish
# from .zanderNoTT import JasonTheFish

# This is a classic mate-in-one position
fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"
board = chess.Board(fen)
bot = JasonTheFish(board)

best_move = bot.get_best_move(depth=3)
if str(best_move) == "f3f7":
    print("✅ TEST PASSED: Mate in 1 found.")
else:
    print(f"❌ TEST FAILED: Expected f3f7, got {best_move}")

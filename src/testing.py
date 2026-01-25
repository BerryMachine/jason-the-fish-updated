import chess
from zander import JasonTheFish
# from zanderTT import JasonTheFish
# from .zanderNoTT import JasonTheFish

def mate_one():
    # This is a classic mate-in-one position
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1"
    board = chess.Board(fen)
    bot = JasonTheFish(board)

    best_move = bot.get_best_move(depth=3)
    if str(best_move) == "f3f7":
        print("huzza: Mate in 1 found.")
    else:
        print(f"NOOOO: Expected f3f7, got {best_move}")

    bot.cleanup()

def test_promotion():
    board = chess.Board("8/P7/8/8/8/8/2K5/k7 w - - 0 1")
    bot = JasonTheFish(board)
    
    print("Testing...")
    best_move = bot.get_best_move(depth=3)
    
    if str(best_move) == "a7a8q":
        print("huzza: promote")
    else:
        print(f"NOOOO: Expected big moves, got {best_move}")
    
    bot.cleanup()

def test_underpromotion():
    # FEN: White pawn on a7, White king b6. Black king b8, Black rook c8.
    # a8=N is checkmate. a8=Q is a blunder/draw.
    board = chess.Board("1kr5/P7/1K6/8/8/8/8/8 w - - 0 1")
    bot = JasonTheFish(board)

    print("Testing...")
    best_move = bot.get_best_move(depth=3)
    
    if best_move and best_move.promotion == chess.KNIGHT:
        print("huzza: promote and mate")
    elif best_move and best_move.promotion == chess.QUEEN:
        print("NOOOO: wrong promote")
    else:
        print(f"NOOOO: Expected big moves, got {best_move}")
    
    bot.cleanup()

if __name__ == "__main__":
    test_promotion()

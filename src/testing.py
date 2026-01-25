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

def test_mate_three():
    board = chess.Board("r3k2r/ppp2pp1/3q4/4n1Bp/3pP1n1/3P4/PPP1B1PP/R2Q1RK1 b - - 0 1")
    expected = ["e5f3", "d6h2", "h2h1"]
    responses = ["f1f3", "g1f1"]
    bot = JasonTheFish(board)

    print("Position")
    print(board, "\n")

    print("Testing...")

    for i in range(3):
        print(f"JasonTheFish is thinking... (Turn: {'White' if board.turn else 'Black'})")

        print("-----------------------")
        best_move = bot.get_best_move(depth=4)
        print("-----------------------")

        print()
        print("got move")
        print()

        if str(best_move) == expected[i]:
            print("correct #1")
            board.push(best_move)

            if board.is_checkmate():
                print("huzza: checkmated")
                return 0

            board.push(chess.Move.from_uci(responses[i]))
            print()
        else:
            print("NOOOO: wrong move")
            print(board)


if __name__ == "__main__":
    test_mate_three()

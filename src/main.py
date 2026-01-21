from .utils import chess_manager, GameContext
from .zander import JasonTheFish
import chess
import time

# Write code here that runs once
# Can do things like load models from huggingface, make connections to subprocesses, etcwenis
bota = None

@chess_manager.entrypoint
def test_func(ctx: GameContext):
    global bota

    if bota is None:
        bota = JasonTheFish(ctx.board)
    else:
        bota.board = ctx.board

    print(f"JasonTheFish is thinking... (Turn: {'White' if ctx.board.turn else 'Black'})")

    best_move = bota.get_best_move(depth=3)

    print()
    print("got move")
    print()

    if best_move:
        return best_move
    
    # Fallback if search fails
    print(ctx.board.legal_moves)
    return list(ctx.board.legal_moves)[0]



@chess_manager.reset
def reset_func(ctx: GameContext):
    global bota
    if bota is not None:
        print("Cleaning up engine process...")
        bota.cleanup()
        bota = None

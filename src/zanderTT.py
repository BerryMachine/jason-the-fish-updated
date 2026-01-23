import chess
import chess.engine
import chess.polyglot
import math
import torch
from model import JasonNNUE

################################# Constants #################################

#MODEL_PATH = ""
STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"

# Transposition table entry types
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

MATE_SCORE = 30000

#############################################################################

# Transposition table entry attributes
class TTEntry:
    __slots__ = ("depth", "value", "flag", "best_move")
    def __init__(self, depth, value, flag, best_move):
        self.depth = depth
        self.value = value
        self.flag = flag
        self.best_move = best_move

class JasonTheFish:
    def __init__(self, board):
        self.board = board

        # model ###########
        # self.device = "cpu"
        # self.model = JasonNNUE().to(self.device)
        # self.model.eval()
        # torch.set_num_threads(1)
        
        # # load weights
        # self.model.load_state_dict(torch.load(MODEL_PATH))

        # try:
        #     self.model = torch.compile(self.model, mode="reduce-overhead")
        #     print("huzza - torch.compiled.")
        # except Exception as e:
        #     print(f"NOOOO - torch.compile failed ({e})")
        # model ###########

        self.tt = {}

        # Fallback debugging
        self.stockfish_model = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) # temp stockfish eval

        # DEBUG
        self.nodes = 0

    # def eval(self):
    #     return self.model.eval_single(self.board)

    # temp stockfish eval for testing
    def eval_stockfish(self, curr_depth):
        self.nodes += 1

        info = self.stockfish_model.analyse(self.board, chess.engine.Limit(depth=1))
        score = info["score"].pov(self.board.turn)

        if score.is_mate():
            m = score.mate()
            return (MATE_SCORE - curr_depth) if m > 0 else (-MATE_SCORE + curr_depth)
        
        return score.score()

    # quiescence search
    def q_search(self, alpha, beta, curr_depth):
        stand_pat = self.eval_stockfish(curr_depth) # eval

        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        for move in self.board.legal_moves:
            if self.board.is_capture(move) or self.board.gives_check(move):
                self.board.push(move)
                score = -self.q_search(-beta, -alpha, curr_depth + 1)
                self.board.pop()

                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score
        return alpha

    def negamax(self, depth, alpha, beta, curr_depth):
        # check game over
        if self.board.is_game_over():
            if self.board.is_checkmate():
                return -MATE_SCORE + curr_depth
            else:
                return 0

        # draw / repetition detection
        if self.board.is_repetition(2) or self.board.can_claim_fifty_moves():
            return 0
        
        key = chess.polyglot.zobrist_hash(self.board)
        tt_entry = self.tt.get(key)
        depth_rem = depth - curr_depth

        # refer to transposition table
        if tt_entry and tt_entry.depth >= depth_rem:
            val = tt_entry.value
            if val > 20000: val -= curr_depth  # Adjust mate score
            elif val < -20000: val += curr_depth

            if tt_entry.flag == EXACT: return val
            elif tt_entry.flag == LOWERBOUND: alpha = max(alpha, val)
            elif tt_entry.flag == UPPERBOUND: beta = min(beta, val)

            if alpha >= beta:
                return val

        # end recursion
        if curr_depth == depth:
            return self.q_search(alpha, beta, curr_depth)
        

        moves = list(self.board.legal_moves)

        # 1. Search captures & checks first
        moves.sort(key=lambda m: self.board.is_capture(m) or self.board.gives_check(m), reverse=True)
        # 2. Search best move
        if tt_entry and tt_entry.best_move in moves:
            moves.remove(tt_entry.best_move)
            moves.insert(0, tt_entry.best_move)
        
        max_score = -50000
        best_move = None
        orig_alpha = alpha

        for move in moves:
            self.board.push(move)
            score = -self.negamax(depth, -beta, -alpha, curr_depth + 1)
            self.board.pop()

            if score >= beta:
                tt_val = beta
                if tt_val > 20000: tt_val -= curr_depth
                if tt_val < -20000: tt_val += curr_depth

                self.tt[key] = TTEntry(depth_rem, beta, LOWERBOUND, move)
                return beta
            
            if score > alpha:
                alpha = score
                best_move = move

            if score > max_score:
                max_score = score

        tt_val = max_score
        if tt_val > 20000: tt_val -= curr_depth
        if tt_val < -20000: tt_val += curr_depth

        
        if tt_val <= orig_alpha:
            self.tt[key] = TTEntry(depth_rem, tt_val, UPPERBOUND, best_move)
        else:
            self.tt[key] = TTEntry(depth_rem, tt_val, EXACT, best_move)
        
        return tt_val
    
    def get_best_move(self, depth):
        self.nodes = 0
        best_move = None
        max_val = -50000
        alpha = -50000
        beta = 50000

        for move in self.board.legal_moves:
            self.board.push(move)
            val = -self.negamax(depth, -beta, -alpha, 1)
            self.board.pop()
            
            if val > max_val:
                max_val = val
                best_move = move
            
            alpha = max(alpha, val)

        print(f"NODES EVALUATED AT DEPTH {depth}: {self.nodes}")

        return best_move
    
    def cleanup(self):
        self.tt.clear()
        self.stockfish_model.quit()

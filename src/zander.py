import chess
import chess.engine
import math
import torch
from .model import JasonNNUE

################################# Constants #################################

#MODEL_PATH = ""
STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"

# Transposition table entry types
EXACT = 0
LOWER_BOUND = 1
UPPER_BOUND = 2

#############################################################################



class JasonTheFish:
    def __init__(self, board):
        self.board = board
        self.nodes = 0

        # model ###########
        #self.device = "cpu"
        #self.model = JasonNNUE().to(self.device)
        
        # load weights
        # self.model.load_state_dict(torch.load(MODEL_PATH))
        
        #self.model.eval()
        #try:
        #    self.model = torch.compile(self.model, mode="reduce-overhead")
        #    print("huzza - torch.compile successful.")
        #except Exception as e:
        #    print(f"NOOOO - torch.compile failed ({e}).")
        # model ###########

        self.tt = {}

        self.stockfish_model = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) # temp stockfish eval

    def eval(self, curr_depth):
        return self.nnue.eval_single(self.board)

    # temp stockfish eval for testing
    def eval_stockfish(self, curr_depth):
        self.nodes += 1 # count evals

        info = self.stockfish_model.analyse(self.board, chess.engine.Limit(depth=1))
        score = info["score"].pov(self.board.turn)

        if score.is_mate():
            m = score.mate()
            return (30000 - curr_depth) if m > 0 else (-30000 + curr_depth)
        
        return score.score()

    # quiescence search
    def q_search(self, alpha, beta, curr_depth):
        stand_pat = self.eval_stockfish(curr_depth) # eval

        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        for move in self.board.legal_moves:
            if self.board.is_capture(move):
                self.board.push(move)
                score = -self.q_search(-beta, -alpha, curr_depth + 1)
                self.board.pop()

                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score
        return alpha

    def negamax(self, depth, alpha, beta, curr_depth):
        # draw / repetition detection
        if self.board.is_repetition(2):
            return 0

        if self.board.can_claim_fifty_moves():
            return 0

        # end recursion
        if curr_depth == depth:
            return self.q_search(alpha, beta, curr_depth)
        
        # simple heuristic to optimize alpha-beta
        # implement more in-depth sorting of moves later
        moves = sorted(self.board.legal_moves, key=lambda m: self.board.is_capture(m), reverse=True)

        if not moves: # checkmate or stalemate
            if self.board.is_check():
                return -30000 + curr_depth
            else:
                return 0
            
        max_score = -50000

        for move in moves:
            self.board.push(move)
            score = -self.negamax(depth, -beta, -alpha, curr_depth + 1)
            self.board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
            if score > max_score:
                max_score = score
        
        return max_score
    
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
        self.stockfish_model.quit()

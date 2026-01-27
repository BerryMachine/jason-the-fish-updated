import chess
import chess.engine
import chess.polyglot
import torch
from .model import (JasonNNUE,
                    get_feature_indices,
                    get_dual_indices)

################################# Constants #################################

#MODEL_PATH = ""
STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"

# Transposition table entry types
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

# magic numbers
MATE_SCORE = 30000
MATE_CUTOFF = 29000 # scores above this area treated as mate related
MAX_TT_ENTRIES = 1000000 # when tt entries get too old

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
        self.move_count = 0

        # model ###########
        self.device = "cpu"
        self.model = JasonNNUE().to(self.device)
        self.model.eval()
        torch.set_num_threads(1)
        
        # # load weights
        # self.model.load_state_dict(torch.load(MODEL_PATH))

        try:
            self.model = torch.compile(self.model, mode="reduce-overhead")
            print("huzza - torch.compiled.")
        except Exception as e:
            print(f"NOOOO - torch.compile failed ({e})")
        # model ###########

        self.tt = {}

        self.acc_stack = []
        self.init_acc()

        # Fallback debugging
        self.stockfish_model = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) # temp stockfish eval

        # DEBUG
        self.nodes = 0

    def init_acc(self):
        w_indices, b_indices = get_dual_indices(self.board)
        
        embedding_dim = self.model.embedding_bag.embedding_dim
        white_acc = torch.zeros(embedding_dim)
        black_acc = torch.zeros(embedding_dim)
        
        weights = self.model.embedding_bag.weight.detach()

        # 3. Sum the weights for the starting position
        for i in w_indices:
            white_acc += weights[i]
        for i in b_indices:
            black_acc += weights[i]
            
        self.acc_stack.append((white_acc, black_acc))

    def update_acc(self, move: chess.Move):
        prev_white, prev_black = self.acc_stack[-1]
        new_white = prev_white.clone()
        new_black = prev_black.clone()
        
        weights = self.model.embedding_bag.weight.detach()

        from_sq = move.from_square
        to_sq = move.to_square
        piece = self.board.piece_at(from_sq)

        # 1. Remove moved piece
        w_idx, b_idx = get_feature_indices(piece, from_sq)
        new_white -= weights[w_idx]
        new_black -= weights[b_idx]

        # 2. Captures
        if self.board.is_capture(move):
            if self.board.is_en_passant(move): # en-passant (capture pawn)
                # captured pawn is on row of from_sq and column of to_sq.
                captured_square = chess.square(chess.square_file(to_sq), chess.square_rank(from_sq))
                captured_piece = self.board.piece_at(captured_square)
            else: # normal capture
                captured_square = to_sq
                captured_piece = self.board.piece_at(to_sq)
            
            if captured_piece:
                w_idx, b_idx = get_feature_indices(captured_piece, captured_square)
                new_white -= weights[w_idx]
                new_black -= weights[b_idx]

        # castling (move rook)
        if self.board.is_castling(move):
            if self.board.is_queenside_castling(move): # rook queenside castling
                r_from, r_to = (chess.A1, chess.D1) if piece.color == chess.WHITE else (chess.A8, chess.D8)
            else: # rook kingside castling
                r_from, r_to = (chess.H1, chess.F1) if piece.color == chess.WHITE else (chess.H8, chess.F8)
            
            rook = self.board.piece_at(r_from)
            w_idx, b_idx = get_feature_indices(rook, r_from)
            new_white -= weights[w_idx]
            new_black -= weights[b_idx]

            w_idx, b_idx = get_feature_indices(rook, r_to)
            new_white += weights[w_idx]
            new_black += weights[b_idx]
        
        # promotion (add promoted piece)
        if move.promotion:
            promoted_piece = chess.Piece(move.promotion, piece.color)
            w_idx, b_idx = get_feature_indices(promoted_piece, to_sq)
            new_white += weights[w_idx]
            new_black += weights[b_idx]
        
        # 3. Add moved piece
        else:
            w_idx, b_idx = get_feature_indices(piece, to_sq)
            new_white += weights[w_idx]
            new_black += weights[b_idx]
        
        self.acc_stack.append((new_white, new_black))
        
            
    # def eval(self):
    #     return self.model.eval_single(self.board)

    # temp stockfish eval for testing
    def eval_stockfish(self, curr_depth):
        self.nodes += 1

        if self.board.is_insufficient_material():
            return 0

        info = self.stockfish_model.analyse(self.board, chess.engine.Limit(depth=1))
        score = info["score"].pov(self.board.turn)

        if score.is_mate():
            m = score.mate()
            return (MATE_SCORE - curr_depth) if m > 0 else (-MATE_SCORE + curr_depth)
        
        if score is None:
            print(f"[DEBUG] \n {self.board}")

        return score.score()

    # quiescence search
    def q_search(self, alpha, beta, curr_depth):
        # check game over
        if self.board.is_game_over():
            if self.board.is_checkmate():
                return -MATE_SCORE + curr_depth
            else:
                return 0

        stand_pat = self.eval_stockfish(curr_depth) # eval

        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        for move in self.board.legal_moves:
            if self.board.is_capture(move) or self.board.gives_check(move) or move.promotion:
                self.update_acc(move)
                self.board.push(move)
                score = -self.q_search(-beta, -alpha, curr_depth + 1)
                self.board.pop()
                self.acc_stack.pop()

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
        if self.board.is_repetition(3) or self.board.can_claim_fifty_moves():
            return 0
        
        # tt lookup
        key = chess.polyglot.zobrist_hash(self.board)
        tt_entry = self.tt.get(key)
        depth_rem = depth - curr_depth

        # refer to transposition table
        if tt_entry and tt_entry.depth >= depth_rem:
            val = tt_entry.value
            if val > MATE_CUTOFF: val -= curr_depth  # Adjust mate score
            elif val < -MATE_CUTOFF: val += curr_depth

            if tt_entry.flag == EXACT: return val
            elif tt_entry.flag == LOWERBOUND: alpha = max(alpha, val)
            elif tt_entry.flag == UPPERBOUND: beta = min(beta, val)

            if alpha >= beta:
                return val

        # end recursion
        if curr_depth == depth:
            return self.q_search(alpha, beta, curr_depth)

        # move ordering
        tt_best_move = tt_entry.best_move if tt_entry else None
        def move_score(move):
            if move == tt_best_move: return 4
            if move.promotion == chess.QUEEN or move.promotion == chess.KNIGHT: return 3
            if self.board.is_capture(move): return 2
            if self.board.gives_check(move): return 1
            else: return 0

        moves = sorted(self.board.legal_moves, key=move_score, reverse=True)
        
        max_score = -50000
        best_move = None
        orig_alpha = alpha

        for move in moves:
            self.update_acc(move)
            self.board.push(move)
            score = -self.negamax(depth, -beta, -alpha, curr_depth + 1)
            self.board.pop()
            self.acc_stack.pop()

            if score >= beta:
                tt_val = beta
                if tt_val > MATE_CUTOFF: tt_val -= curr_depth
                elif tt_val < -MATE_CUTOFF: tt_val += curr_depth
                self.store_tt(key, TTEntry(depth_rem, tt_val, LOWERBOUND, move))
                return beta
            
            if score > alpha:
                alpha = score
                best_move = move

            if score > max_score:
                max_score = score

        tt_val = max_score
        if tt_val > MATE_CUTOFF: tt_val -= curr_depth
        if tt_val < -MATE_CUTOFF: tt_val += curr_depth

        
        if tt_val <= orig_alpha:
            self.store_tt(key, TTEntry(depth_rem, tt_val, UPPERBOUND, best_move))
        else:
            self.store_tt(key, TTEntry(depth_rem, tt_val, EXACT, best_move))
        
        return tt_val

    def store_tt(self, key, entry):
        old = self.tt.get(key)
        if old is None or entry.depth >= old.depth:
            if len(self.tt) >= MAX_TT_ENTRIES:
                self.tt.pop(next(iter(self.tt)))
            self.tt[key] = entry

    
    def get_best_move(self, depth):
        self.nodes = 0
        best_move = None
        
        for iter in range(1, depth + 1):
            max_val = -50000
            alpha = -50000
            beta = 50000

            temp_best_move = None

            # Use TT move if available for the root
            key = chess.polyglot.zobrist_hash(self.board)
            root_tt = self.tt.get(key)
            tt_move = root_tt.best_move if root_tt else None

            # moves sorting
            def root_move_score(m):
                score = 0
                if m == tt_move: score += 10
                if m.promotion == chess.QUEEN: score += 5
                return score

            moves = sorted(self.board.legal_moves, key=root_move_score, reverse=True)

            for move in moves:
                self.update_acc(move)
                self.board.push(move)
                val = -self.negamax(iter, -beta, -alpha, 1)
                self.board.pop()
                self.acc_stack.pop()
                
                if val > max_val:
                    max_val = val
                    temp_best_move = move
                
                alpha = max(alpha, val)
            
            best_move = temp_best_move
            print(f"[DEBUG] - Depth {iter} | Nodes: {self.nodes} | Best move: {best_move}")
            print(f"[DEBUG] - Alpha: {alpha}")

            # if alpha > MATE_SCORE - 100:
                # break

        print(f"NODES EVALUATED AT DEPTH {depth}: {self.nodes}")
        print(len(self.tt))

        self.move_count += 1

        return best_move
    
    def cleanup(self):
        self.tt.clear()
        self.stockfish_model.quit()

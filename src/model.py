import chess
import torch
import torch.nn as nn

# 0-5 for "friendly", 6-11 for "enemy"
PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# side-neutral sparse indices function
def get_sparse_indices(board):
    indices = []
    friendly = board.turn

    for p_idx, piece in enumerate(PIECES):
        # friendly (0 - 5)
        for sq in board.pieces(piece, friendly):
            # flip board (sq ^ 56) if friendly is black
            relative_sq = sq if friendly == chess.WHITE else sq ^ 56
            indices.append(p_idx * 64 + relative_sq)
        
        # enemy (6 - 11)
        for sq in board.pieces(piece, not friendly):
            relative_sq = sq if friendly == chess.WHITE else sq ^ 56
            indices.append((p_idx + 6)* 64 + relative_sq)
    
    return torch.tensor(indices, dtype=torch.long)

# single piece index
def get_feature_indices(piece: chess.Piece, square):
    p_type = piece.piece_type - 1

    if piece.color == chess.WHITE:
        w_piece_idx = p_type        # 0-5
        b_piece_idx = p_type + 6   # 6-11 (Enemy from Black's POV)
    else:
        w_piece_idx = p_type + 6   # 6-11 (Enemy from White's POV)
        b_piece_idx = p_type       # 0-5 (Friendly from Black's POV)
    
    return w_piece_idx * 64 + square, \
           b_piece_idx * 64 + (square ^ 56) # Vertical flip: sq ^ 56

# for two accumulator
def get_dual_indices(board: chess.Board):
    w_indices = []
    b_indices = []

    # get indices of each piece
    for sq, p in board.piece_map().items():
        w_idx, b_idx = get_feature_indices(p, sq)
        w_indices.append(w_idx)
        b_indices.append(b_idx)

    return torch.tensor(w_indices, dtype=torch.long), \
           torch.tensor(b_indices, dtype=torch.long)


class JasonNNUE(nn.Module):
    def __init__(self, embedding_dim=256):
        super().__init__()

        # vocab: 768 piece-sq inputs
        self.embedding_bag = nn.EmbeddingBag(768, embedding_dim, mode='sum')

        self.layers = nn.Sequential(
            nn.Linear(embedding_dim * 2, 32),
            nn.Hardtanh(0, 1), # clipped ReLU
            nn.Linear(32, 32),
            nn.Hardtanh(0, 1),
            nn.Linear(32, 1)
        )
    
    def forward(self, w_indices, w_offsets, b_indices, b_offsets):
        w_acc = self.embedding_bag(w_indices, w_offsets)
        b_acc = self.embedding_bag(b_indices, b_offsets)

        x = torch.cat((w_acc, b_acc), dim=1)
        return self.layers(x)
    
    # single inference during actual games
    def eval_single(self, board, device="cpu"):
        w_idx, b_idx = get_dual_indices(board)
        off = torch.tensor([0], device=device)
        
        with torch.no_grad():
            if board.turn == chess.WHITE:
                out = self.forward(w_idx.to(device), off, b_idx.to(device), off)
            else:
                out = self.forward(b_idx.to(device), off, w_idx.to(device), off)
                
        return out.item()









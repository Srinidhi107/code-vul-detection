"""Independent Dual-Stream Graph Transformer for C/C++ Vulnerability Detection.

Architecture (strictly independent of UniXcoder — no pretrained LLM embeddings fed in):
- Stream A (Bidirectional CPG Graph Transformer):
    * Node input x: [N, 33]
        - x[:, :17]          -> 17-dim one-hot node type projection
        - x[:, 17:27].long() -> 10 node code token IDs -> nn.Embedding + masked mean/max pool
        - x[:, 27:33]        -> 6 binary security / syntax flags projection
    * Edge input edge_attr: [E] long edge types (0..4 forward + 5..9 reverse = 10)
    * 4x Pre-LN Edge-Aware TransformerConv blocks (hidden_dim=256) with residual + FFN
    * Readout: MeanPool + MaxPool + AttentionGatePool -> [B, 256]
- Stream B (Built-in CodeSequenceEncoder):
    * seq_tokens: [B, max_seq_len] (Head+Tail 512 tokens from train-only vocab)
    * Token Embedding -> 2-layer BiGRU -> Learned Attention Pooling -> [B, 256]
- Structured Feature Stream:
    * Standardized graph_vec [B, 32] + code_vec [B, 32] -> MLP -> [B, 128]
- Gated Cross-Modal Fusion Head:
    * Learnable soft gates over [graph_emb, seq_emb, struct_emb] -> MLP -> 2 logits
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax


class CodeSequenceEncoder(nn.Module):
    """Built-in sequence encoder (BiGRU + Attention Pooling) for C/C++ token IDs."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, seq_tokens: torch.Tensor) -> torch.Tensor:
        # seq_tokens: [B, L]
        if seq_tokens.dim() == 1:
            seq_tokens = seq_tokens.unsqueeze(0)
        seq_tokens = seq_tokens.long().clamp(0, self.embedding.num_embeddings - 1)
        mask = seq_tokens.ne(self.pad_idx)  # [B, L]

        emb = self.emb_drop(self.embedding(seq_tokens))  # [B, L, E]
        out, _ = self.gru(emb)                           # [B, L, H]
        out = self.norm(out)

        # Attention pooling (mask out PAD positions safely)
        scores = self.attn_score(out).squeeze(-1)        # [B, L]
        # Guarantee at least one position unmasked per row to avoid all -inf softmax NaN
        all_pad = ~mask.any(dim=1, keepdim=True)
        safe_mask = mask | (all_pad & (torch.arange(seq_tokens.size(1), device=seq_tokens.device) == 0).unsqueeze(0))
        scores = scores.masked_fill(~safe_mask, -1e4)
        attn_w = torch.softmax(scores, dim=1).unsqueeze(-1)
        attn_pool = (out * attn_w).sum(dim=1)            # [B, H]

        # Masked max pooling
        out_masked = out.masked_fill(~safe_mask.unsqueeze(-1), -1e4)
        max_pool = out_masked.max(dim=1).values          # [B, H]

        return self.out_proj(torch.cat([attn_pool, max_pool], dim=-1))


class GraphTransformerBlock(nn.Module):
    """Pre-LN edge-aware Graph Transformer block using PyG `TransformerConv`."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        edge_dim: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            edge_dim=edge_dim,
            dropout=dropout,
            beta=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        h_norm = self.norm1(h)
        h_attn = self.conv(h_norm, edge_index, edge_attr=edge_emb)
        h = h + self.drop1(h_attn)
        h = h + self.ffn(self.norm2(h))
        return h


class AttentionReadout(nn.Module):
    """Node-level attention pooling for PyG batched graphs."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        scores = self.gate(h).float()  # [N, 1] in fp32 for numerical stability under AMP
        weights = pyg_softmax(scores, batch, num_nodes=num_graphs)
        weighted = h.float() * weights
        out = torch.zeros(num_graphs, h.size(-1), device=h.device, dtype=torch.float32)
        out.index_add_(0, batch, weighted)
        return out.to(h.dtype)


class DualStreamGraphTransformer(nn.Module):
    """Dual-Stream Graph Transformer combining CPG graph + sequence + graph/code vectors."""

    def __init__(
        self,
        vocab_size: int,
        num_node_types: int = 17,
        node_tok_len: int = 10,
        num_security_flags: int = 6,
        num_edge_types: int = 10,
        graph_vec_dim: int = 32,
        code_vec_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        edge_emb_dim: int = 64,
        token_emb_dim: int = 128,
        seq_hidden_dim: int = 256,
        struct_hidden_dim: int = 128,
        dropout: float = 0.25,
        num_classes: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_node_types = num_node_types
        self.node_tok_len = node_tok_len
        self.num_security_flags = num_security_flags
        self.hidden_dim = hidden_dim

        # Node feature encoders for x[:, :17], x[:, 17:27], x[:, 27:33]
        self.node_type_proj = nn.Linear(num_node_types, hidden_dim // 2)
        self.node_tok_emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.node_tok_proj = nn.Linear(128, hidden_dim // 2)  # mean + max
        self.sec_flag_proj = nn.Linear(num_security_flags, hidden_dim // 4)

        fuse_in = (hidden_dim // 2) + (hidden_dim // 2) + (hidden_dim // 4)
        self.node_input_proj = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Edge type embedding (5 forward + 5 reverse = 10)
        self.edge_emb = nn.Embedding(num_edge_types, edge_emb_dim)

        # 4 Graph Transformer layers
        self.layers = nn.ModuleList([
            GraphTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                edge_dim=edge_emb_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.attn_readout = AttentionReadout(hidden_dim)
        self.graph_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stream B: Built-in Code Sequence Encoder
        self.seq_encoder = CodeSequenceEncoder(
            vocab_size=vocab_size,
            emb_dim=token_emb_dim,
            hidden_dim=seq_hidden_dim,
            dropout=dropout,
            pad_idx=0,
        )

        # Stream C: Structured graph_vec (32) + code_vec (32)
        self.struct_mlp = nn.Sequential(
            nn.Linear(graph_vec_dim + code_vec_dim, struct_hidden_dim),
            nn.LayerNorm(struct_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(struct_hidden_dim, struct_hidden_dim),
            nn.LayerNorm(struct_hidden_dim),
            nn.GELU(),
        )

        # Cross-modal gated fusion
        fusion_dim = hidden_dim + seq_hidden_dim + struct_hidden_dim
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim, 3),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def _encode_nodes(self, x: torch.Tensor) -> torch.Tensor:
        nt_end = self.num_node_types
        tok_end = nt_end + self.node_tok_len
        flag_end = tok_end + self.num_security_flags

        node_type = x[:, :nt_end].float()
        tok_ids = x[:, nt_end:tok_end].long().clamp(0, self.vocab_size - 1)
        sec_flags = x[:, tok_end:flag_end].float()

        h_type = F.gelu(self.node_type_proj(node_type))
        h_flag = F.gelu(self.sec_flag_proj(sec_flags))

        tok_e = self.node_tok_emb(tok_ids)  # [N, 10, 64]
        tok_mask = tok_ids.ne(0)            # [N, 10]
        denom = tok_mask.sum(dim=1, keepdim=True).clamp(min=1).to(tok_e.dtype)
        tok_mean = (tok_e * tok_mask.unsqueeze(-1).to(tok_e.dtype)).sum(dim=1) / denom

        all_pad = ~tok_mask.any(dim=1, keepdim=True)
        safe_mask = tok_mask | (all_pad & (torch.arange(tok_ids.size(1), device=tok_ids.device) == 0).unsqueeze(0))
        tok_max = tok_e.masked_fill(~safe_mask.unsqueeze(-1), -1e4).max(dim=1).values
        # Zero out dummy max when all tokens were padding
        tok_max = tok_max * (~all_pad).to(tok_e.dtype)
        h_tok = F.gelu(self.node_tok_proj(torch.cat([tok_mean, tok_max], dim=-1)))

        return self.node_input_proj(torch.cat([h_type, h_tok, h_flag], dim=-1))

    def forward(
        self,
        data,
    ) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr.long().clamp(0, self.edge_emb.num_embeddings - 1)
        batch = data.batch if hasattr(data, "batch") and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        # Stream A: Graph Transformer
        h = self._encode_nodes(x)
        e_emb = self.edge_emb(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e_emb)
        h = self.graph_norm(h)

        g_mean = global_mean_pool(h, batch, size=num_graphs)
        g_max = global_max_pool(h, batch, size=num_graphs)
        g_attn = self.attn_readout(h, batch, num_graphs)
        graph_emb = self.graph_proj(torch.cat([g_mean, g_max, g_attn], dim=-1))

        # Stream B: CodeSequenceEncoder
        seq_tokens = data.seq_tokens
        if seq_tokens.dim() == 1:
            seq_tokens = seq_tokens.view(num_graphs, -1)
        seq_emb = self.seq_encoder(seq_tokens)

        # Stream C: Structured graph_vec + code_vec
        g_vec = data.graph_vec.float().view(num_graphs, -1)
        c_vec = data.code_vec.float().view(num_graphs, -1)
        struct_emb = self.struct_mlp(torch.cat([g_vec, c_vec], dim=-1))

        # Gated fusion
        concat = torch.cat([graph_emb, seq_emb, struct_emb], dim=-1)
        gates = self.gate_net(concat)  # [B, 3]
        fused = torch.cat([
            graph_emb * (0.5 + gates[:, 0:1]),
            seq_emb * (0.5 + gates[:, 1:2]),
            struct_emb * (0.5 + gates[:, 2:3]),
        ], dim=-1)

        return self.classifier(fused)

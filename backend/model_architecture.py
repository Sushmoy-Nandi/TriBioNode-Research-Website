import torch
import torch.nn as nn
import torch.nn.functional as F

class SequenceTransformerEncoder(nn.Module):
    def __init__(self, vocab_size=300, d_model=256, n_heads=4, n_layers=2, max_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq_tokens, seq_mask):
        x = self.token_emb(seq_tokens) + self.pos_emb[:, :seq_tokens.size(1), :]
        key_padding_mask = (seq_mask == 0)
        h = self.transformer(x, src_key_padding_mask=key_padding_mask)
        mask_expanded = seq_mask.unsqueeze(-1)
        h_pool = (h * mask_expanded).sum(dim=1) / (mask_expanded.sum(dim=1) + 1e-8)
        return self.norm(h_pool)


# --- 2. VIEW 2: 2D Multi-Scale Hierarchical Graph & BRICS Motif Encoder ---
# (Note: Molecular Fingerprint Projection removed to enforce pure structural graph hierarchy)
class HierarchicalAtomMotifGNN(nn.Module):
    def __init__(self, atom_dim=79, motif_dim=32, d_model=256, n_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.atom_proj = nn.Linear(atom_dim, d_model)
        self.gnn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])

        # Bipartite Motif Transformer
        self.motif_proj = nn.Linear(motif_dim, d_model)
        motif_encoder = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model*2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.motif_transformer = nn.TransformerEncoder(motif_encoder, num_layers=2)

        # Hierarchical Combination Layer (Atom Graph + BRICS Motifs)
        self.combine = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

    def forward(self, atom_feats, adj_matrix, atom_mask, motif_feats, atom_to_motif, motif_mask):
        # 1. Atom GNN message passing with MSGG joint awareness
        h_atom = self.atom_proj(atom_feats)
        for gnn in self.gnn_layers:
            deg = adj_matrix.sum(dim=-1, keepdim=True) + 1e-8
            norm_adj = adj_matrix / deg
            h_msg = torch.bmm(norm_adj, h_atom)
            h_atom = h_atom + gnn(h_msg)

        mask_exp = atom_mask.unsqueeze(-1)
        h_atom_pool = (h_atom * mask_exp).sum(dim=1) / (mask_exp.sum(dim=1) + 1e-8)

        # 2. Bipartite Atom-to-Motif Pooling
        h_bipartite = torch.bmm(atom_to_motif.transpose(1, 2), h_atom)
        h_motif = h_bipartite + self.motif_proj(motif_feats)

        # Motif Transformer
        motif_key_mask = (motif_mask == 0)
        h_motif_trans = self.motif_transformer(h_motif, src_key_padding_mask=motif_key_mask)
        m_mask_exp = motif_mask.unsqueeze(-1)
        h_motif_pool = (h_motif_trans * m_mask_exp).sum(dim=1) / (m_mask_exp.sum(dim=1) + 1e-8)

        # Combined Hierarchical View 2 Embedding
        h_view2 = self.combine(torch.cat([h_atom_pool, h_motif_pool], dim=-1))
        return h_view2


# --- 3. VIEW 3: 3D Spatial Conformer & E(3)-Equivariant Geometric Encoder ---
class Equivariant3DConformerEGNN(nn.Module):
    def __init__(self, in_dim=79, n_rbf=16, d_model=256, n_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.node_proj = nn.Linear(in_dim, d_model)
        self.rbf_proj = nn.Linear(n_rbf, d_model)

        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2 + n_rbf, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])

        self.coord_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1)
            ) for _ in range(n_layers)
        ])

        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, atom_feats, pos_3d, rbf_dist, atom_mask):
        B, N, _ = atom_feats.shape
        h = self.node_proj(atom_feats)
        x = pos_3d.clone()

        mask = atom_mask.unsqueeze(-1)
        pair_mask = (mask * mask.transpose(1, 2))

        for layer, coord_mlp in zip(self.layers, self.coord_mlps):
            h_i = h.unsqueeze(2).expand(B, N, N, self.d_model)
            h_j = h.unsqueeze(1).expand(B, N, N, self.d_model)
            edge_input = torch.cat([h_i, h_j, rbf_dist], dim=-1)
            m_ij = layer(edge_input) * pair_mask.unsqueeze(-1)

            diff_x = x.unsqueeze(2) - x.unsqueeze(1)
            weight_x = coord_mlp(m_ij)
            x_update = (diff_x * weight_x * pair_mask.unsqueeze(-1)).sum(dim=2)
            x = x + x_update
            h = h + m_ij.sum(dim=2)

        h_pool = (h * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        return self.out_norm(h_pool)


# --- 4. Dynamic View Gating & Cross-Modal Transformer Fusion ---
class DynamicViewGating(nn.Module):
    def __init__(self, d_model=256, n_views=3):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model * n_views, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, n_views)
        )

    def forward(self, v1, v2, v3):
        concat_v = torch.cat([v1, v2, v3], dim=-1)
        logits = self.gate_mlp(concat_v)
        weights = F.softmax(logits, dim=-1)
        return weights


class CrossModalTransformerFusion(nn.Module):
    def __init__(self, d_model=256, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, v1, v2, v3):
        views_seq = torch.stack([v1, v2, v3], dim=1)
        fused_seq = self.transformer(views_seq)
        fused_emb = fused_seq.mean(dim=1)
        return self.norm(fused_emb)


# --- 5. Unified TriBioNode v2 Model with Separate View Output Heads ---
class TriBioNodeV2Model(nn.Module):
    def __init__(self, d_model=256, num_tasks=1, task_type="regression", dropout=0.15):
        super().__init__()
        self.d_model = d_model
        self.task_type = task_type
        self.num_tasks = num_tasks

        # Three Distinct View Encoders
        self.view1_encoder = SequenceTransformerEncoder(d_model=d_model, dropout=dropout)
        self.view2_encoder = HierarchicalAtomMotifGNN(d_model=d_model, dropout=dropout)
        self.view3_encoder = Equivariant3DConformerEGNN(d_model=d_model, dropout=dropout)

        # Dynamic Gating & Cross-Modal Fusion
        self.gating = DynamicViewGating(d_model=d_model, n_views=3)
        self.fusion = CrossModalTransformerFusion(d_model=d_model, dropout=dropout)

        # Individual Separate View Prediction Heads
        self.head_v1 = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, num_tasks)
        )
        self.head_v2 = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, num_tasks)
        )
        self.head_v3 = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, num_tasks)
        )

        # Contrastive Learning Projection Head (MMCL)
        self.cl_proj1 = nn.Linear(d_model, 128)
        self.cl_proj2 = nn.Linear(d_model, 128)
        self.cl_proj3 = nn.Linear(d_model, 128)

        # Unified TriBioNode Multi-Modal Prediction Head
        self.pred_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_tasks)
        )

    def forward(self, batch):
        # Extract individual view representations
        h_v1 = self.view1_encoder(batch["seq_tokens"], batch["seq_mask"])
        h_v2 = self.view2_encoder(
            batch["atom_feats"], batch["adj_matrix"], batch["atom_mask"],
            batch["motif_feats"], batch["atom_to_motif"], batch["motif_mask"]
        )
        h_v3 = self.view3_encoder(
            batch["atom_feats"], batch["pos_3d"], batch["rbf_dist"], batch["atom_mask"]
        )

        # Individual View Predictions
        pred_v1 = self.head_v1(h_v1)
        pred_v2 = self.head_v2(h_v2)
        pred_v3 = self.head_v3(h_v3)

        # Dynamic Gating
        gate_weights = self.gating(h_v1, h_v2, h_v3)
        w1, w2, w3 = gate_weights[:, 0:1], gate_weights[:, 1:2], gate_weights[:, 2:3]
        h_gated = w1 * h_v1 + w2 * h_v2 + w3 * h_v3

        # Cross-Modal Transformer Fusion
        h_fused = self.fusion(h_v1, h_v2, h_v3)
        h_combined = torch.cat([h_gated, h_fused], dim=-1)

        # Final Unified Prediction
        preds = self.pred_mlp(h_combined)

        # Contrastive projections
        z1 = F.normalize(self.cl_proj1(h_v1), dim=-1)
        z2 = F.normalize(self.cl_proj2(h_v2), dim=-1)
        z3 = F.normalize(self.cl_proj3(h_v3), dim=-1)

        return {
            "preds": preds,
            "pred_v1": pred_v1,
            "pred_v2": pred_v2,
            "pred_v3": pred_v3,
            "h_v1": h_v1,
            "h_v2": h_v2,
            "h_v3": h_v3,
            "gate_weights": gate_weights,
            "h_fused": h_combined,
            "z1": z1, "z2": z2, "z3": z3
        }

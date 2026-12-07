"""
model_stignf.py
===============
A from-scratch PyTorch implementation of STIGNF:

    X. Yin and C. Xia, "A Spatial-Temporal Interactive Graph Networks Fusion
    for Traffic Prediction," IJCNN 2025, DOI 10.1109/IJCNN64981.2025.11227328.

The authors did not release code, so every module below is built from the
paper's equations (the "Eq." numbers in the comments are the paper's).
Wherever the paper leaves a detail open, the line is marked
"IMPLEMENTATION CHOICE"; all of them are listed in code_changes.md.

Tensor layout used INSIDE this file:  (B, T, N, D)
    B = batch size, T = time steps, N = sensors (graph nodes), D = channels.
The model's public forward() takes and returns Graph WaveNet's layout, so
engine.py, train.py and test.py can treat both models the same way.

How the pieces fit (Fig. 2 of the paper):

    speed (B,P,N,1) -> input_fc -> H (B,P,N,D)
    time features   -> STEmbedding -> STE_P (B,P,N,D) and STE_Q (B,Q,N,D)
    encoder:  H = H + STIGCN(H + STE_P)        (one or more blocks)
    TransformAttention(H, STE_P, STE_Q) -> H (B,Q,N,D)
    decoder:  H = H + STIGCN(H + STE_Q)        (one or more blocks)
    output_fc -> prediction (B,Q,N,1)

Inside each STIGCN block (Eq. 3-15):

    H_TCNN = TCNN(H)
    H_AGCN = AGCN(H_TCNN)   (adaptive graph, Eq. 4-7)
    H_DGCN = DGCN(H_TCNN)   (dynamic graph,  Eq. 8-11)
    STILS: the two branches modulate each other, then pass again through
           TCNN and their graph convolution (Eq. 12-14)
    H_out = GeLU(FC([H_TCNN, H_AGCN, H_DGCN]))  (Eq. 15)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Graph construction
# ---------------------------------------------------------------------------
class NonLinearAdaptiveGraph(nn.Module):
    """Non-linear adaptive adjacency matrix (Eq. 5-6).

        A_adp = softmax( ReLU( tanh(V1 A1) tanh(V2 A2)^T ) )

    V1, V2 : (N, emb_dim) learnable node embeddings.
    A1, A2 : (emb_dim, emb_dim) learnable weight matrices. They are what
             separate this graph from Graph WaveNet's softmax(ReLU(E1 E2^T)).

    The forward pass takes no input: the graph depends only on parameters,
    so it is the same for every sample (a "static" learned graph).

    This class is also used by model.py (Graph WaveNet backbone) when
    --adptype nonlinear is set, so both models share one definition.
    """

    def __init__(self, num_nodes, emb_dim, init_v1=None, init_v2=None):
        super().__init__()
        v1 = torch.randn(num_nodes, emb_dim) if init_v1 is None else init_v1.detach().clone()
        v2 = torch.randn(num_nodes, emb_dim) if init_v2 is None else init_v2.detach().clone()
        self.V1 = nn.Parameter(v1)
        self.V2 = nn.Parameter(v2)
        # IMPLEMENTATION CHOICE: the paper only says A1, A2 are "randomly
        # initialized". Xavier initialisation keeps V A in tanh's useful range
        # (a unit-normal A would push most entries into saturation).
        self.A1 = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.A2 = nn.Parameter(torch.empty(emb_dim, emb_dim))
        nn.init.xavier_uniform_(self.A1)
        nn.init.xavier_uniform_(self.A2)

    def forward(self):
        left = torch.tanh(self.V1 @ self.A1)     # (N, emb_dim)
        right = torch.tanh(self.V2 @ self.A2)    # (N, emb_dim)
        scores = F.relu(left @ right.t())        # (N, N), Eq. 6 inner part
        return F.softmax(scores, dim=1)          # each row sums to 1


class DynamicGraph(nn.Module):
    """Input-conditioned dynamic adjacency matrix (Eq. 9-10).

        A_dyn1 = softmax( ReLU( H . mu / sqrt(c) ) )         mu: (T, c, N)
        A_dyn2 = softmax( ReLU( H_sum H_sum^T / sqrt(c) ) )  H_sum = sum of H over time
        A_dyn  = softmax( FC( A_dyn1 || A_dyn2 ) )            FC maps 2 -> 1

    Input  h: (B, T, N, c). Output: (B, N, N), one graph per sample, so the
    graph changes with the traffic in each input window.
    """

    def __init__(self, num_nodes, channels, seq_len):
        super().__init__()
        # mu has the paper's shape t x c x n. In "H . mu", each node's whole
        # (time x channel) history is projected onto one learnable vector per
        # target node, giving an N x N score matrix.
        self.mu = nn.Parameter(torch.empty(seq_len, channels, num_nodes))
        nn.init.xavier_uniform_(self.mu)
        self.fc = nn.Linear(2, 1)  # fuses the two graphs, Eq. 10
        self.scale = math.sqrt(channels)

    def forward(self, h):
        # A_dyn1: contract over time (t) and channels (c), keep node pairs.
        a1 = torch.einsum('btnc,tcm->bnm', h, self.mu) / self.scale     # (B, N, N)
        a1 = F.softmax(F.relu(a1), dim=-1)
        # A_dyn2: similarity of each pair of nodes after summing over time.
        h_sum = h.sum(dim=1)                                               # (B, N, c)
        a2 = torch.bmm(h_sum, h_sum.transpose(1, 2)) / self.scale        # (B, N, N)
        a2 = F.softmax(F.relu(a2), dim=-1)
        # Eq. 10: stack along a new last dimension, FC 2 -> 1, softmax.
        a = torch.stack([a1, a2], dim=-1)                                 # (B, N, N, 2)
        return F.softmax(self.fc(a).squeeze(-1), dim=-1)                  # (B, N, N)


# ---------------------------------------------------------------------------
# 2. Temporal and graph convolution layers
# ---------------------------------------------------------------------------
class TCNN(nn.Module):
    """Temporal CNN (Eq. 3).

        H_mid  = GeLU( Conv2d( Padding(H) ) )
        H_TCNN = Tanh( Dropout( Conv2d(H_mid) ) )

    Two convolutions slide along the time axis only (kernel 1 x k), with
    different kernel sizes k1 and k2, so each output step mixes a few
    neighbouring time steps.

    IMPLEMENTATION CHOICE: the paper does not give k1, k2 or the padding.
    We use (k1, k2) = (3, 2) by default and pad the input once by
    (k1 - 1) + (k2 - 1) steps, split across both ends, so the output keeps
    the input length T. That is required because Eq. 7, 11 and 15 add or
    concatenate H_TCNN with tensors of the same length.
    """

    def __init__(self, channels, kernel_sizes=(3, 2), dropout=0.3):
        super().__init__()
        k1, k2 = kernel_sizes
        total_pad = (k1 - 1) + (k2 - 1)
        self.pad_left = total_pad // 2
        self.pad_right = total_pad - self.pad_left
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=(1, k1))
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(1, k2))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):                          # h: (B, T, N, D)
        x = h.permute(0, 3, 2, 1)                  # (B, D, N, T): Conv2d wants channels second
        x = F.pad(x, (self.pad_left, self.pad_right))  # pads the last axis (time)
        x = F.gelu(self.conv1(x))                  # length T + k2 - 1
        x = torch.tanh(self.dropout(self.conv2(x)))  # length T
        return x.permute(0, 3, 2, 1)               # back to (B, T, N, D)


class AGCN(nn.Module):
    """Adaptive graph convolution (Eq. 4 and 7).

        H_AGCN = A_adp H_TCNN W          (Eq. 4)
        H_AGCN = H_AGCN * P + H_TCNN     (Eq. 7; P is shared with DGCN)

    A_adp is passed in (built once per forward pass by the model).
    """

    def __init__(self, channels):
        super().__init__()
        self.W = nn.Linear(channels, channels, bias=False)  # Eq. 4 has no bias term

    def forward(self, h_tcnn, adj, P):
        # adj (N, N): row n says how much node n listens to every node m.
        h = torch.einsum('nm,btmd->btnd', adj, h_tcnn)      # (B, T, N, D)
        h = self.W(h)
        return h * P + h_tcnn


class DGCN(nn.Module):
    """Dynamic graph convolution (Eq. 8 and 11).

        H_DGCN = A_dyn H_TCNN W          (Eq. 8)
        H_DGCN = H_DGCN * P + H_TCNN     (Eq. 11)

    IMPLEMENTATION CHOICE: A_dyn is rebuilt from whatever tensor this layer
    receives, so the second pass inside STILS (Eq. 14) gets a fresh graph
    from the updated features.
    """

    def __init__(self, num_nodes, channels, seq_len):
        super().__init__()
        self.graph = DynamicGraph(num_nodes, channels, seq_len)
        self.W = nn.Linear(channels, channels, bias=False)

    def forward(self, h_tcnn, P):
        adj = self.graph(h_tcnn)                             # (B, N, N)
        h = torch.einsum('bnm,btmd->btnd', adj, h_tcnn)
        h = self.W(h)
        return h * P + h_tcnn


# ---------------------------------------------------------------------------
# 3. The STIGCN block (Fig. 2b)
# ---------------------------------------------------------------------------
class STIGCN(nn.Module):
    """Spatial-Temporal Interactive Graph Convolution block (Eq. 3-15).

    IMPLEMENTATION CHOICES:
      * P (Eq. 7, 11) has shape (T, N, D), one per block, initialised to
        ones so that at the start Eq. 7 and 11 are plain residual sums.
      * The second pass in Eq. 14 reuses the SAME AGCN and DGCN layers
        (the arrows marked (3) in Fig. 2b point back into them), and uses a
        separate TCNN for each branch (the TCNN box inside STILS).
    """

    def __init__(self, num_nodes, channels, seq_len, kernel_sizes=(3, 2), dropout=0.3):
        super().__init__()
        self.tcnn = TCNN(channels, kernel_sizes, dropout)     # top TCNN in Fig. 2b
        self.agcn = AGCN(channels)
        self.dgcn = DGCN(num_nodes, channels, seq_len)
        self.tcnn_a = TCNN(channels, kernel_sizes, dropout)   # STILS, adaptive branch
        self.tcnn_d = TCNN(channels, kernel_sizes, dropout)   # STILS, dynamic branch
        self.P = nn.Parameter(torch.ones(seq_len, num_nodes, channels))
        self.fc_out = nn.Linear(3 * channels, channels)       # Eq. 15

    def forward(self, h, adj_adp):
        h_tcnn = self.tcnn(h)                                  # Eq. 3
        h_agcn = self.agcn(h_tcnn, adj_adp, self.P)            # Eq. 4, 7
        h_dgcn = self.dgcn(h_tcnn, self.P)                     # Eq. 8-11

        # Spatial-temporal interactive learning strategy (STILS)
        ha = h_agcn * torch.tanh(h_dgcn)                       # Eq. 12, both terms use the
        hd = h_dgcn * torch.tanh(h_agcn)                       # values from before the update
        h_agcn = h_agcn + ha                                   # Eq. 13
        h_dgcn = h_dgcn + hd
        h_agcn = self.agcn(self.tcnn_a(h_agcn), adj_adp, self.P)   # Eq. 14
        h_dgcn = self.dgcn(self.tcnn_d(h_dgcn), self.P)

        fused = torch.cat([h_tcnn, h_agcn, h_dgcn], dim=-1)    # (B, T, N, 3D)
        return F.gelu(self.fc_out(fused))                      # Eq. 15


# ---------------------------------------------------------------------------
# 4. Spatial-temporal embedding and transform attention
# ---------------------------------------------------------------------------
class STEmbedding(nn.Module):
    """Spatial-temporal embedding generator (Section IV.A, Fig. 2d).

    Spatial part: fixed node2vec vectors of the distance graph (see
    generate_se.py), passed through a small MLP.
    Temporal part: one-hot day of week (7) and one-hot time of day
    (steps_per_day = 288 for 5-minute data), concatenated, through an MLP.
    STE = spatial + temporal, broadcast to (B, T, N, D).

    IMPLEMENTATION CHOICE: both MLPs are Linear -> GeLU -> Linear, following
    GMAN, which STIGNF's STE and transform attention are modelled on.
    use_dow=False drops the day-of-week part. Use it for weekday-only
    training, where the weekend one-hot rows would otherwise never be trained.
    """

    def __init__(self, se, d_model, steps_per_day=288, use_dow=True):
        super().__init__()
        se = torch.as_tensor(se, dtype=torch.float32)
        self.register_buffer('se', se)                    # (N, se_dim), not trained
        self.fc_se = nn.Sequential(nn.Linear(se.shape[1], d_model), nn.GELU(),
                                   nn.Linear(d_model, d_model))
        self.steps_per_day = steps_per_day
        self.use_dow = use_dow
        te_dim = steps_per_day + (7 if use_dow else 0)
        self.fc_te = nn.Sequential(nn.Linear(te_dim, d_model), nn.GELU(),
                                   nn.Linear(d_model, d_model))

    def forward(self, tod_idx, dow_idx=None):
        # tod_idx, dow_idx: (B, T_total) integer indices
        te = F.one_hot(tod_idx, self.steps_per_day).float()
        if self.use_dow:
            te = torch.cat([F.one_hot(dow_idx, 7).float(), te], dim=-1)
        te = self.fc_te(te)                                # (B, T_total, D)
        se = self.fc_se(self.se)                           # (N, D)
        return se[None, None, :, :] + te[:, :, None, :]    # (B, T_total, N, D)


class TransformAttention(nn.Module):
    """Transform attention (Eq. 16-17, Fig. 2c).

    For every sensor, each FUTURE step attends over the HISTORICAL steps:
        query from STE_Q (future), key from STE_P (history),
        value from the encoder output H.
    Multi-head: D = num_heads x head_dim. Output: GeLU(FC(concat heads)).

    IMPLEMENTATION CHOICE: Eq. 16 as printed takes the query from STE_P and
    the key from STE_Q. With P = Q = 12 that still runs, but it contradicts
    the paper's own text ("the importance of each historical time step for
    future predictions"), Fig. 2c and GMAN, so we follow the text. Eq. 17
    omits the fully connected layer that the text describes; we include it.
    """

    def __init__(self, d_model, num_heads):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError('d_model must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.fc_q = nn.Linear(d_model, d_model)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, h_enc, ste_p, ste_q):
        q = F.gelu(self.fc_q(ste_q))     # (B, Q, N, D)
        k = F.gelu(self.fc_k(ste_p))     # (B, P, N, D)
        v = F.gelu(self.fc_v(h_enc))     # (B, P, N, D)
        B, Q, N, D = q.shape
        P = k.shape[1]
        # Split D into heads and move time to the end: (B, N, heads, T, head_dim)
        q = q.reshape(B, Q, N, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        k = k.reshape(B, P, N, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        v = v.reshape(B, P, N, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)   # (B, N, h, Q, P)
        attn = torch.softmax(scores, dim=-1)        # weights over historical steps
        out = attn @ v                              # (B, N, h, Q, head_dim)
        out = out.permute(0, 3, 1, 2, 4).reshape(B, Q, N, D)
        return F.gelu(self.fc_out(out))


# ---------------------------------------------------------------------------
# 5. The full model
# ---------------------------------------------------------------------------
class STIGNF(nn.Module):
    """STIGNF encoder - transform attention - decoder (Fig. 2a).

    Arguments
        num_nodes     N
        se            (N, se_dim) node2vec spatial embedding (numpy or tensor)
        in_len, out_len   P and Q (12 and 12 in all our experiments)
        d_model       hidden size D (paper: 64)
        num_heads     attention heads (paper: 8, so head_dim = 64 / 8 = 8)
        adp_dim       embedding size of the adaptive graph; None means d_model
        enc_layers, dec_layers   STIGCN blocks per side (IMPLEMENTATION CHOICE:
                      1 each, as drawn in Fig. 2a)
        kernel_sizes  TCNN kernels (k1, k2)
        dropout       TCNN dropout
        steps_per_day 288 for 5-minute data
        use_dow       include day-of-week in the STE
        in_dim        number of input traffic features (1 = speed)

    forward(x, ycov)
        x    : (B, C, N, P) Graph WaveNet layout. Channel 0 = scaled speed,
               channel 1 = time of day in [0, 1), channel 2 = day of week
               (0 = Monday). Make the data with generate_training_data.py --dow.
        ycov : (B, 2, N, Q) the time-of-day and day-of-week channels of the
               FUTURE steps (y[..., 1:] in train.py). They are calendar facts
               known in advance, never the target values.
        returns (B, Q, N, 1), the same layout as Graph WaveNet's output.
    """

    def __init__(self, num_nodes, se, in_len=12, out_len=12, d_model=64, num_heads=8,
                 adp_dim=None, enc_layers=1, dec_layers=1, kernel_sizes=(3, 2),
                 dropout=0.3, steps_per_day=288, use_dow=True, in_dim=1):
        super().__init__()
        self.in_len, self.out_len = in_len, out_len
        self.in_dim = in_dim
        self.steps_per_day = steps_per_day
        self.use_dow = use_dow
        # IMPLEMENTATION CHOICE: two-layer FC in and out, as in GMAN.
        self.input_fc = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(),
                                      nn.Linear(d_model, d_model))
        self.ste = STEmbedding(se, d_model, steps_per_day, use_dow)
        # IMPLEMENTATION CHOICE: one adaptive graph for the whole model,
        # built once per forward pass and shared by every block (as in
        # Graph WaveNet); each block has its own dynamic graph layer.
        self.adaptive_graph = NonLinearAdaptiveGraph(num_nodes, adp_dim or d_model)
        self.encoder = nn.ModuleList([STIGCN(num_nodes, d_model, in_len, kernel_sizes, dropout)
                                      for _ in range(enc_layers)])
        self.transform_attention = TransformAttention(d_model, num_heads)
        self.decoder = nn.ModuleList([STIGCN(num_nodes, d_model, out_len, kernel_sizes, dropout)
                                      for _ in range(dec_layers)])
        self.output_fc = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                       nn.Linear(d_model, 1))

    def _time_indices(self, cov):
        """cov: (B, >=1 or >=2, N, T) with time of day first, then day of week."""
        tod = torch.round(cov[:, 0, 0, :] * self.steps_per_day).long() % self.steps_per_day
        dow = None
        if self.use_dow:
            if cov.shape[1] < 2:
                raise ValueError('STIGNF needs a day-of-week channel: build the data '
                                 'with generate_training_data.py --dow, or pass --no_dow.')
            dow = torch.round(cov[:, 1, 0, :]).long().clamp(0, 6)
        return tod, dow

    def forward(self, x, ycov):
        speed = x[:, :self.in_dim].permute(0, 3, 2, 1)           # (B, P, N, in_dim)
        tod_p, dow_p = self._time_indices(x[:, self.in_dim:])
        tod_q, dow_q = self._time_indices(ycov)
        tod = torch.cat([tod_p, tod_q], dim=1)                    # (B, P+Q)
        dow = torch.cat([dow_p, dow_q], dim=1) if self.use_dow else None

        ste = self.ste(tod, dow)                                  # (B, P+Q, N, D)
        ste_p, ste_q = ste[:, :self.in_len], ste[:, self.in_len:]
        adj = self.adaptive_graph()                               # (N, N)

        h = self.input_fc(speed)                                  # (B, P, N, D)
        # IMPLEMENTATION CHOICE: the STE is added to each block's input and
        # the block output is added back as a residual (Fig. 2a).
        for block in self.encoder:
            h = h + block(h + ste_p, adj)
        h = self.transform_attention(h, ste_p, ste_q)             # (B, Q, N, D)
        for block in self.decoder:
            h = h + block(h + ste_q, adj)
        return self.output_fc(h)                                  # (B, Q, N, 1)

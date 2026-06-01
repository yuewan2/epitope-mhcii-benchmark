import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveHead(nn.Module):
    def __init__(self, emb_dim, out_dim):
        super(ContrastiveHead, self).__init__()
        self.fc_1 = nn.Linear(emb_dim, out_dim)
        self.fc_2 = nn.Linear(emb_dim, out_dim)

    def forward(self, x):
        """
        :param x: encoded representation of size (bsz, csz, target_len, emb_dim)
        """
        p_z = self.fc_1(x[:, 0, 0])
        m_z = self.fc_2(x[:, 1, 0] + x[:, 2, 0])

        return p_z, m_z


class LinearPredictionHead(nn.Module):
    def __init__(self, emb_dim, dropout=0.3, **kwargs):
        super(LinearPredictionHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(emb_dim, 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, p_z, m_z):
        """
        :param p_z: positive encoded representation of size (bsz, emb_dim)
        :param m_z: negative encoded representation of size (bsz, emb_dim)
        """
        z = torch.cat([p_z, m_z], dim=-1)
        return self.fc(z)


class BilinearPredictionHead(nn.Module):
    def __init__(self, emb_dim, rank=-1, dropout=0.3, **kwargs):
        super().__init__()
        self.rank = rank
        self.dropout = nn.Dropout(dropout)
        if self.rank < 0:
            self.scorer = nn.Bilinear(emb_dim, emb_dim, 1, bias=True)
        else:
            self.pm_1 = nn.Parameter(torch.randn(emb_dim, rank))
            self.pm_2 = nn.Parameter(torch.randn(emb_dim, rank))
            self.bias = nn.Parameter(torch.zeros(1))

        self.reset_parameters()

    def reset_parameters(self):
        if self.rank < 0:
            nn.init.xavier_uniform_(self.scorer.weight)
        else:
            nn.init.xavier_uniform_(self.pm_1)
            nn.init.xavier_uniform_(self.pm_2)
            nn.init.zeros_(self.bias)

    def forward(self, p_z, m_z):
        p_z, m_z = self.dropout(p_z), self.dropout(m_z)
        if self.rank < 0:
            return self.scorer(p_z, m_z).squeeze(-1)  # Bilinear product
        else:
            p_z = p_z @ self.pm_1
            m_z = m_z @ self.pm_2
            score = (p_z * m_z).sum(dim=-1)  # Elementwise dot product
            return score + self.bias


class PositionWisePredictionHead(nn.Module):
    def __init__(self, emb_dim, dropout=0.3, **kwargs):
        super(PositionWisePredictionHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(emb_dim, 1),
        )

    def forward(self, p_x):
        """
        :param p_z: positive encoded representation of size (bsz, seq_len+1, emb_dim)
        """
        return self.fc(p_x)


class CoreRegionPredictionHead(nn.Module):
    def __init__(self, in_channel=1, hidden_channel=64, window_size=9, dropout=0.3, **kwargs):
        super(CoreRegionPredictionHead, self).__init__()

        self.window_size = window_size
        self.dropout = dropout
        self.conv_2d = nn.Sequential(
            nn.Conv2d(in_channel, hidden_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channel),
            nn.Dropout(self.dropout),
            nn.GELU(),
            nn.Conv2d(hidden_channel, hidden_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channel),
            nn.GELU(),
        )
        self.gate_nn = nn.Conv2d(hidden_channel, 1, kernel_size=1)

        self.sliding_window = nn.Conv1d(
            in_channels=hidden_channel,
            out_channels=1,  # single score per window
            kernel_size=self.window_size,  # size of the window to pool over
            stride=1,
            padding=0
        )

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.conv_2d:
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.gate_nn.weight)
        if self.gate_nn.bias is not None:
            nn.init.zeros_(self.gate_nn.bias)

        nn.init.xavier_uniform_(self.sliding_window.weight)

    def forward(self, attn_map: torch.Tensor):
        """
        :param attn_map: attention map of size (bsz, p_seq_len, m_seq_len)
        """
        x = self.conv_2d(attn_map.unsqueeze(1))

        # Aggregate along the mhcii dimension
        gate_weight = F.softmax(self.gate_nn(x), dim=-1)
        x_pooled = torch.sum(x * gate_weight, dim=-1)

        # Apply 1D convolution to get the core region scores
        window_score = self.sliding_window(x_pooled).squeeze(1)
        return window_score



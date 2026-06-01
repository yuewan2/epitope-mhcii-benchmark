from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flash_attn.modules.mha import MHA
    from flash_attn.bert_padding import unpad_input, pad_input

    FLASH_AVAILABLE = True
except:
    print("FlashAttention cannot be loaded properly. Using standard PyTorch MultiheadAttention instead.")
    FLASH_AVAILABLE = False

from epibind.models.multihead_attention import MultiheadAttention
from epibind.models.rotary import RotaryEmbedding
from epibind.models.misc import SwiGLU
from epibind.models.encoder_layer import SelfAttentionEncoderLayer, LocalGlobalEncoderLayer, ConvolutionalEncoderLayer


class SelfAttentionEncoder(nn.Module):
    def __init__(self, feat_dim, esm_dim, emb_dim, nhead, num_layers, dropout=0.1,
                 flash_attention=False, use_esm=True, **kwargs):
        super(SelfAttentionEncoder, self).__init__()

        # Embedding layer for sequence features and ESM token representations
        self.feat_lin = nn.Sequential(
            nn.Linear(feat_dim, emb_dim // 2),
            nn.GELU(),
            nn.Linear(emb_dim // 2, emb_dim)
        )
        self.emb_lin = None
        if use_esm:
            self.emb_lin = nn.Sequential(
                nn.Linear(esm_dim, emb_dim * 2),
                nn.GELU(),
                nn.Linear(emb_dim * 2, emb_dim)
            )

        self.dropout = nn.Dropout(dropout)
        self.special_token = nn.Embedding(3, emb_dim)  # 0: padding, 1: cls, 2: sep

        # Self-attention encoder layers
        self.layers = nn.ModuleList(
            [SelfAttentionEncoderLayer(emb_dim, nhead, dropout, flash_attention=flash_attention) for _ in
             range(num_layers)])
        self.out_lin = nn.Linear(emb_dim, emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.feat_lin[0].weight)
        nn.init.xavier_uniform_(self.feat_lin[2].weight)
        if self.emb_lin is not None:
            nn.init.xavier_uniform_(self.emb_lin[0].weight)
            nn.init.xavier_uniform_(self.emb_lin[2].weight)
        nn.init.xavier_uniform_(self.out_lin.weight)
        nn.init.xavier_uniform_(self.special_token.weight)

    def forward(self, feat, emb, padding_mask, special_token=None):
        x = self.feat_lin(feat)
        if self.emb_lin is not None:
            x += self.emb_lin(emb)

        bsz, target_len, emb_dim = x.size()
        x_mask = padding_mask

        if special_token is None:
            special_token = torch.zeros(bsz, target_len, dtype=torch.long, device=x.device)
            special_token[:, 0] = 1  # cls token

        x *= (special_token == 0).unsqueeze(-1)
        x += self.special_token(special_token) * (special_token > 0).unsqueeze(-1)

        for layer in self.layers:
            x = layer(x, x_mask)
        x = self.out_lin(x)

        x = x.view(bsz, target_len, emb_dim)

        return x


class StructureTokenEncoder(nn.Module):
    def __init__(self, emb_dim, nhead, num_layers, vocab_size=2048, dropout=0.1, **kwargs):
        super(StructureTokenEncoder, self).__init__()

        self.st_emb = nn.Embedding(vocab_size + 1, emb_dim)  # 0-2047: structure token, 2048: padding
        self.st_lin = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.GELU(),
            nn.Linear(emb_dim * 2, emb_dim)
        )

        self.dropout = nn.Dropout(dropout)
        self.special_token = nn.Embedding(3, emb_dim)  # 0: padding, 1: cls, 2: sep

        # Self-attention encoder layers
        self.layers = nn.ModuleList([SelfAttentionEncoderLayer(emb_dim, nhead, dropout) for _ in range(num_layers)])
        self.out_lin = nn.Linear(emb_dim, emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.st_lin[0].weight)
        nn.init.xavier_uniform_(self.st_lin[2].weight)
        nn.init.xavier_uniform_(self.out_lin.weight)
        nn.init.xavier_uniform_(self.special_token.weight)

    def forward(self, struct_token, padding_mask, special_token=None):
        x = self.st_lin(self.st_emb(struct_token))

        bsz, target_len, emb_dim = x.size()
        x_mask = padding_mask

        if special_token is None:
            special_token = torch.zeros(bsz, target_len, dtype=torch.long, device=x.device)
            special_token[:, 0] = 1  # cls token

        x *= (special_token == 0).unsqueeze(-1)
        x += self.special_token(special_token) * (special_token > 0).unsqueeze(-1)

        for layer in self.layers:
            x = layer(x, x_mask)
        x = self.out_lin(x)

        x = x.view(bsz, target_len, emb_dim)

        return x


class ConvolutionalEncoder(nn.Module):
    def __init__(self, feat_dim, esm_dim, emb_dim, kernel_sizes, num_layers, dropout=0.1, **kwargs):
        """
        Args:
            vocab_size (int): Size of the vocabulary (number of unique amino acids).
            embedding_dim (int): Dimension of the embedding layer.
            num_filters (int): Number of filters for each filter size.
            filter_sizes (list): List of filter sizes (e.g., [3, 5, 7]).
            output_dim (int): Dimension of the output embedding.
            dropout (float): Dropout probability.
        """
        super(ConvolutionalEncoder, self).__init__()

        # Embedding layer for sequence features and ESM token representations
        self.feat_lin = nn.Sequential(
            nn.Linear(feat_dim, emb_dim // 2),
            nn.GELU(),
            nn.Linear(emb_dim // 2, emb_dim)
        )
        self.emb_lin = nn.Sequential(
            nn.Linear(esm_dim, emb_dim * 2),
            nn.GELU(),
            nn.Linear(emb_dim * 2, emb_dim)
        )

        self.dropout = nn.Dropout(dropout)
        self.special_token = nn.Embedding(3, emb_dim)  # 0: padding, 1: cls, 2: sep

        # Convolutional layers (multi-kernel)
        self.multi_kernel_convs = nn.ModuleList([
            nn.ModuleList([
                nn.Conv1d(
                    in_channels=emb_dim,
                    out_channels=emb_dim,
                    kernel_size=ks,
                    padding=ks // 2
                )
                for _ in range(num_layers)
            ])
            for ks in kernel_sizes
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(emb_dim) for _ in range(num_layers)
        ])
        self.act = SwiGLU(emb_dim)
        self.out_lin = nn.Linear(emb_dim * len(kernel_sizes), emb_dim)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.feat_lin[0].weight)
        nn.init.xavier_uniform_(self.feat_lin[2].weight)
        nn.init.xavier_uniform_(self.emb_lin[0].weight)
        nn.init.xavier_uniform_(self.emb_lin[2].weight)
        nn.init.xavier_uniform_(self.out_lin.weight)
        nn.init.xavier_uniform_(self.special_token.weight)
        for conv_layers in self.multi_kernel_convs:
            for conv, _ in zip(conv_layers, self.norms):
                nn.init.xavier_uniform_(conv.weight)

    def forward(self, feat, emb, padding_mask, special_token=None):
        x = self.feat_lin(feat) + self.emb_lin(emb)

        bsz, target_len, emb_dim = x.size()
        x_mask = padding_mask.unsqueeze(1)

        if special_token is None:
            special_token = torch.zeros(bsz, target_len, dtype=torch.long, device=x.device)
            special_token[:, 0] = 1

        x *= (special_token == 0).unsqueeze(-1)
        x += self.special_token(special_token) * (special_token > 0).unsqueeze(-1)

        # Permute to [batch_size, embedding_dim, seq_len] for Conv1d
        x = x.permute(0, 2, 1)

        # Apply Convolutional layers
        multi_kernel_features = []
        for conv_layers in self.multi_kernel_convs:
            layer_output = x  # Start with embedding output

            for conv, norm in zip(conv_layers, self.norms):
                residual = layer_output  # (batch_size, hidden_dim, seq_len])
                layer_output = conv(layer_output)  # (batch_size, hidden_dim, seq_len)

                # Mask out padding tokens
                layer_output = layer_output.masked_fill(x_mask, 0)

                # Residual connection and LayerNorm
                layer_output = norm(
                    layer_output.permute(0, 2, 1) + residual.permute(0, 2, 1)
                )
                layer_output = self.dropout(self.act(layer_output))
                layer_output = layer_output.permute(0, 2, 1)

            multi_kernel_features.append(layer_output)  # (batch_size, hidden_dim, seq_len])

        # Concatenate results from different kernel sizes
        # (batch_size, emb_dim * len(kernel_sizes), length)
        multi_kernel_output = torch.cat(multi_kernel_features, dim=1)

        # Project to desired output dimension
        x = self.out_lin(multi_kernel_output.permute(0, 2, 1))

        return x


class SequenceEncoder(nn.Module):
    def __init__(self,
                 method: str,
                 feat_dim: int,
                 esm_dim: int,
                 emb_dim: int,
                 nhead: int = 4,
                 num_layers: int = 5,
                 dropout: float = 0.1,
                 flash_attention: bool = False,
                 use_esm: bool = True,
                 kernel_sizes: List[int] = (5, 9),
                 **kwargs):

        super(SequenceEncoder, self).__init__()

        assert method in ['selfattn', 'conv', 'fused']
        self.method = method

        # Embedding layer for sequence features and ESM token representations
        self.feat_lin = nn.Sequential(
            nn.Linear(feat_dim, emb_dim // 2),
            nn.GELU(),
            nn.Linear(emb_dim // 2, emb_dim)
        )
        self.emb_lin = None
        if use_esm:
            self.emb_lin = nn.Sequential(
                nn.Linear(esm_dim, emb_dim * 2),
                nn.GELU(),
                nn.Linear(emb_dim * 2, emb_dim)
            )

        self.dropout = nn.Dropout(dropout)
        self.special_token = nn.Embedding(3, emb_dim)  # 0: padding, 1: cls, 2: sep

        # Self-attention encoder layers
        if method == 'selfattn':
            self.layers = nn.ModuleList([
                SelfAttentionEncoderLayer(emb_dim, nhead, dropout, flash_attention=flash_attention) \
                for _ in range(num_layers)
            ])
            self.out_lin = nn.Linear(emb_dim, emb_dim)

        elif method == 'conv':
            self.multi_kernel_convs = nn.ModuleList([
                nn.ModuleList([
                    ConvolutionalEncoderLayer(emb_dim, ks, dropout) for _ in range(num_layers)
                ])
                for ks in kernel_sizes
            ])
            self.out_lin = nn.Linear(emb_dim * len(kernel_sizes), emb_dim)

        elif method == 'fused':
            self.layers = nn.ModuleList([
                LocalGlobalEncoderLayer(emb_dim, nhead, dropout, kernal_size=9) \
                for _ in range(num_layers)
            ])
            self.out_lin = nn.Linear(emb_dim, emb_dim)

        else:
            raise ValueError(f"Unknown method: {method}")

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.feat_lin[0].weight)
        nn.init.xavier_uniform_(self.feat_lin[2].weight)
        if self.emb_lin is not None:
            nn.init.xavier_uniform_(self.emb_lin[0].weight)
            nn.init.xavier_uniform_(self.emb_lin[2].weight)
        nn.init.xavier_uniform_(self.out_lin.weight)
        nn.init.xavier_uniform_(self.special_token.weight)

    def forward(self, feat, emb, padding_mask, special_token=None, prev_x=None):
        # prepare the input embeddings
        x = self.feat_lin(feat)
        if self.emb_lin is not None:
            x += self.emb_lin(emb)

        bsz, target_len, emb_dim = x.size()
        x_mask = padding_mask

        if special_token is None:
            special_token = torch.zeros(bsz, target_len, dtype=torch.long, device=x.device)
            special_token[:, 0] = 1  # cls token

        x *= (special_token == 0).unsqueeze(-1)
        x += self.special_token(special_token) * (special_token > 0).unsqueeze(-1)

        if prev_x is not None:
            x += prev_x

        # perform feature updates
        if self.method == 'conv':
            multi_kernel_xs = []
            for layers in self.multi_kernel_convs:
                for layer in layers:
                    x = layer(x, x_mask)
                multi_kernel_xs.append(x)
            x = torch.cat(multi_kernel_xs, dim=-1)  # (batch_size, seq_len, emb_dim * num_kernel))
        else:
            for layer in self.layers:
                x = layer(x, x_mask)  # (batch_size, seq_len, emb_dim)

        x = self.out_lin(x)

        x = x.view(bsz, target_len, emb_dim)

        return x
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


class LocalGlobalEncoderLayer(nn.Module):
    def __init__(self, emb_dim, nhead, dropout=0.1, kernel_size=9, **kwargs):
        super(LocalGlobalEncoderLayer, self).__init__()

        self.local_layer = nn.Conv1d(
            in_channels=emb_dim,
            out_channels=emb_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )

        self.global_layer = MultiheadAttention(
            embed_dim=emb_dim,
            num_heads=nhead,
            use_rotary_embeddings=True,
            batch_first=True,
            dropout=dropout
        )

        self.layer_norm_1 = nn.LayerNorm(emb_dim)
        self.layer_norm_2 = nn.LayerNorm(emb_dim)
        self.layer_norm_3 = nn.LayerNorm(emb_dim)
        self.fc_1 = nn.Linear(emb_dim, emb_dim)
        self.fc_2 = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        # self.act = SwiGLU(emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.local_layer.weight)
        nn.init.xavier_uniform_(self.fc_1.weight)
        nn.init.xavier_uniform_(self.fc_2.weight)

    def forward(self, x, padding_mask):
        # x: feature tensor of size (batch_size, seq_len, emb_dim)
        # padding_mask: padding mask of size (batch_size, seq_len)
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        residue = x
        x = self.layer_norm_1(x)
        x = self.local_layer(x.permute(0, 2, 1)).permute(0, 2, 1)  # convolution as (batch_size, emb_dim, seq_len)
        x += residue  # skip connection

        residue = x  # (batch_size, seq_len, emb_dim)
        x = self.layer_norm_2(x)
        x, _ = self.global_layer(x, key_padding_mask=padding_mask)  # self_attention
        x += residue  # skip connection

        residue = x
        x = self.layer_norm_3(x)  # layernorm
        x = self.fc_2(self.dropout(self.act(self.fc_1(x))))  # projection
        x += residue  # skip connection

        return x


class ConvolutionalEncoderLayer(nn.Module):
    def __init__(self, emb_dim, kernel_size=9, dropout=0.1, **kwargs):
        super(ConvolutionalEncoderLayer, self).__init__()

        self.conv = nn.Conv1d(
            in_channels=emb_dim,
            out_channels=emb_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )

        self.norm = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = SwiGLU(emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x, padding_mask):
        """
        Convolutional Encoder Layer with skip connection and layer normalization.
        :param x: feature tensor of size (batch_size, seq_len, emb_dim)
        :param padding_mask: padding mask of size (batch_size, seq_len)
        :return: updated feature tensor of size (batch_size, seq_len, emb_dim)
        """
        residue = x
        x = self.conv(x.permute(0, 2, 1))  # convolution, results in (batch_size, emb_dim, seq_len)
        x = x.masked_fill(padding_mask.unsqueeze(1), 0).permute(0, 2, 1)

        x += residue  # skip connection
        x = self.dropout(self.act(self.norm(x)))

        return x


class SelfAttentionEncoderLayer(nn.Module):
    def __init__(self, emb_dim, nhead, dropout=0.1, flash_attention=False, **kwargs):
        super(SelfAttentionEncoderLayer, self).__init__()

        if flash_attention and FLASH_AVAILABLE:
            self.flash_attention = True
            self.self_attn = MHA(embed_dim=emb_dim,
                                 num_heads=nhead,
                                 dropout=dropout,
                                 use_flash_attn=True)
            self.rotary = RotaryEmbedding(emb_dim)

        else:
            self.flash_attention = False
            self.self_attn = MultiheadAttention(embed_dim=emb_dim,
                                                num_heads=nhead,
                                                use_rotary_embeddings=True,
                                                batch_first=True,
                                                dropout=dropout)
        self.layer_norm_1 = nn.LayerNorm(emb_dim)
        self.layer_norm_2 = nn.LayerNorm(emb_dim)
        self.fc_1 = nn.Linear(emb_dim, emb_dim)
        self.fc_2 = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        # self.act = SwiGLU(emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc_1.weight)
        nn.init.xavier_uniform_(self.fc_2.weight)

    def forward(self, x, padding_mask):
        batch_size, seq_len, emb_dim = x.size()

        residue = x
        x = self.layer_norm_1(x)  # layernorm

        if self.flash_attention:
            x = self.rotary.forward_single(x)
            qkv, indices, cu_q_lens, max_s = unpad_input(x, ~padding_mask)
            x = self.self_attn(qkv, cu_seqlens=cu_q_lens, max_seqlen=max_s)
            x = pad_input(x, indices, batch_size, seq_len)
        else:
            x, _ = self.self_attn(x, key_padding_mask=padding_mask)  # self_attention

        x = residue + x  # skip connection

        residue = x
        x = self.layer_norm_2(x)  # layernorm
        x = self.fc_2(self.dropout(self.act(self.fc_1(x))))  # projection
        x += residue  # skip connection

        return x
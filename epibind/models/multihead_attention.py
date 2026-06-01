import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Parameter
from epibind.models.rotary import RotaryEmbedding

import uuid


class MultiheadAttention(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 dropout=0.0,
                 bias=True,
                 use_rotary_embeddings: bool = False,
                 batch_first: bool = False,
                 additional_key: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        self.additional_key = additional_key
        assert (
            self.head_dim * num_heads == self.embed_dim
        ), "embed_dim must be divisible by num_heads"

        self.scaling = self.head_dim**-0.5

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        if self.additional_key:
            self.q_proj2 = nn.Linear(embed_dim, embed_dim, bias=bias)
            self.k_proj2 = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.rot_emb = None
        if use_rotary_embeddings:
            self.rot_emb = RotaryEmbedding(dim=self.head_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.constant_(self.out_proj.bias, 0.0)
        if self.additional_key:
            nn.init.xavier_uniform_(self.k_proj2.weight, gain=1 / math.sqrt(2))
            nn.init.xavier_uniform_(self.q_proj2.weight, gain=1 / math.sqrt(2))

    def forward(self,
                query,
                key: Optional[Tensor] = None,
                value: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None,
                key2: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None,
                average_weights: bool = True) -> Tuple[Tensor, Optional[Tensor]]:
        """Input (query, key, value) shape: Length x Batch x Channel

        Args:
            query (Tensor): query tensor of shape `(tgt_len, batch, embed_dim)` if batch_first is False
                else `(batch, tgt_len, embed_dim)`
            key (Tensor, optional): key tensor of shape `(src_len, batch, embed_dim)` if batch_first is False
                else `(batch, src_len, embed_dim)`
            key2 (Tensor, optional): key tensor of shape `(src_len, batch, embed_dim)` if batch_first is False
                else `(batch, src_len, embed_dim)`
            value (Tensor, optional): value tensor of shape `(src_len, batch, embed_dim)` if batch_first is False
                else `(batch, src_len, embed_dim)`
            key_padding_mask (ByteTensor, optional): mask to exclude
                keys that are pads, of shape `(batch, src_len)`, where
                padding elements are indicated by 1s.
            need_weights (bool, optional): return the attention weights,
                averaged over heads (default: False).
            attn_mask (ByteTensor, optional): typically used to
                implement causal attention, where the mask prevents the
                attention from looking forward in time (default: None).
            average_weights (bool, optional): return the average attention
                weights over all heads.
        """
        # apply self attention if key and value are None
        if key is None and value is None:
            key = query
            value = query

        if self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        tgt_len, bsz, embed_dim = query.size()
        src_len = key.size(0)

        # linear projections for query, key, value
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q *= self.scaling

        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)

        if self.rot_emb:  # currently only works for self-attention
            q, k = self.rot_emb(q, k)

        attn_weights = torch.bmm(q, k.transpose(1, 2))
        # todo: apply sparse attention mask?

        if key2 is not None:
            assert self.additional_key, "key2 is not None but `additional_key` is set to False"

            q2 = self.q_proj2(query)
            q2 *= self.scaling
            k2 = self.k_proj2(key2)
            q2 = q2.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
            k2 = k2.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)

            attn_weights += torch.bmm(q2, k2.transpose(1, 2))

        assert list(attn_weights.size()) == [bsz * self.num_heads, tgt_len, src_len]

        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(0)
            attn_weights += attn_mask

        if key_padding_mask is not None:
            # don't attend to padding symbols
            assert key_padding_mask.size(0) == bsz
            assert key_padding_mask.size(1) == src_len

            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf")
            )
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_probs = F.dropout(
            attn_probs,
            p=self.dropout,
            training=self.training,
        )

        attn = torch.bmm(attn_probs, v)
        assert list(attn.size()) == [bsz * self.num_heads, tgt_len, self.head_dim]
        attn = attn.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        attn = self.out_proj(attn)

        if self.batch_first:
            attn = attn.transpose(0, 1)

        attn_weights = attn_probs.view(
            bsz, self.num_heads, tgt_len, src_len
        ).type_as(attn).transpose(1, 0)
        if average_weights:
            attn_weights = attn_weights.mean(dim=0)

        return attn, attn_weights

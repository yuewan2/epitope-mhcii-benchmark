import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from epibind.models.multihead_attention import MultiheadAttention
from epibind.models.misc import SwiGLU


class SeqCrossAttentionLayer(nn.Module):
    def __init__(self, emb_dim, nhead=1, dropout=0.0, additional_key=False, update_m=True, update_p=True):
        super(SeqCrossAttentionLayer, self).__init__()
        assert update_m or update_p, "At least one of update_m or update_p should be True"
        self.update_m = update_m
        self.update_p = update_p

        self.fc_m = None
        self.norm_m2 = None
        self.cross_attn_p2m = None
        if self.update_m:
            self.fc_m = SwiGLU(emb_dim)
            self.norm_m2 = nn.LayerNorm(emb_dim)
            self.cross_attn_p2m = MultiheadAttention(embed_dim=emb_dim,
                                                     num_heads=nhead,
                                                     dropout=dropout,
                                                     batch_first=True,
                                                     use_rotary_embeddings=False)

        self.fc_p = None
        self.norm_p2 = None
        self.cross_attn_m2p = None
        if self.update_p:
            self.fc_p = SwiGLU(emb_dim)
            self.norm_p2 = nn.LayerNorm(emb_dim)
            self.cross_attn_m2p = MultiheadAttention(embed_dim=emb_dim,
                                                     num_heads=nhead,
                                                     dropout=dropout,
                                                     batch_first=True,
                                                     use_rotary_embeddings=False,
                                                     additional_key=additional_key)

        self.norm_m1 = nn.LayerNorm(emb_dim)
        self.norm_p1 = nn.LayerNorm(emb_dim)

        self.norm_p2 = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                p_x,
                m_x,
                p_padding_mask,
                m_padding_mask,
                m_struct_x=None):
        """
        :param p_x: tensor of size (batch_size, seq_len, emb_dim)
        :param m_x: tensor of size (batch_size, seq_len, emb_dim)
        :param p_padding_mask: padding mask of size (batch_size, seq_len), where 1 represents padding
        :param m_padding_mask: padding mask of size (batch_size, seq_len), where 1 represents padding
        :param m_struct_x: tensor of size (batch_size, seq_len), structure token representation
        """

        residue_m, residue_p = m_x, p_x
        m_x, p_x = self.norm_m1(m_x), self.norm_p1(p_x)
        updated_m_x, updated_p_x = m_x, p_x
        interaction_score_1, interaction_score_2 = None, None

        # 1. Update MHC-II chains from interaction between peptide and MHC-II chains
        if self.update_m:
            updated_m_x, interaction_score_1 = self.cross_attn_p2m(
                m_x, p_x, p_x,
                key_padding_mask=p_padding_mask,
            )
            updated_m_x = self.fc_m(self.norm_m2(residue_m + self.dropout(updated_m_x)))

        # 2. Update peptide from interaction between peptide and overall MHC-II chains
        if self.update_p:
            updated_p_x, interaction_score_2 = self.cross_attn_m2p(
                p_x, m_x, m_x,
                key2=m_struct_x,
                key_padding_mask=m_padding_mask,
            )
            updated_p_x = self.fc_p(self.norm_p2(residue_p + self.dropout(updated_p_x)))

        m_x, p_x = updated_m_x, updated_p_x
        return p_x, m_x, (interaction_score_1, interaction_score_2)


class BindInteraction(nn.Module):
    def __init__(
            self,
            emb_dim,
            nhead=1,
            dropout=0.0,
            num_layers=1,
            structure_input_type=None,
            update_m_last=True,
    ):
        super(BindInteraction, self).__init__()
        assert structure_input_type in [None, 'token', 'geometry'], "Invalid structure input type"

        if structure_input_type in [None, 'token']:
            self.layers = nn.ModuleList([
                SeqCrossAttentionLayer(
                    emb_dim, nhead, dropout,
                    additional_key=structure_input_type == 'token',
                    update_m=(update_m_last or i < num_layers - 1),
                    update_p=True
                ) for i in range(num_layers)
            ])
        else:
            pass  # TODO: Implement geometry based cross attention

    def forward(self,
                p_x,
                m_x,
                p_padding_mask,
                m_padding_mask,
                m_struct_x=None):
        """
        :param p_x: tensor of size (batch_size, seq_len, emb_dim)
        :param m_x: tensor of size (batch_size, seq_len, emb_dim)
        :param p_padding_mask: padding mask of size (batch_size, seq_len), where 1 represents padding
        :param m_padding_mask: padding mask of size (batch_size, seq_len), where 1 represents padding
        :param m_struct_x: tensor of size (batch_size, seq_len, emb_dim) or (?), structure representation
        """

        # 1. Update peptide and MHC-II chains from cross interaction
        scores = None
        for layer in self.layers:
            p_x, m_x, scores = layer(p_x, m_x, p_padding_mask, m_padding_mask, m_struct_x=m_struct_x)

        interaction_score = scores[1][:, 1:, 1:]  # ignore the <cls> dimension
        return p_x, m_x, interaction_score

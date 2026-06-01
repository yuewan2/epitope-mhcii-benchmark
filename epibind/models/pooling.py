import torch
import torch.nn as nn


class MeanPooling(nn.Module):
    def __init__(self, emb_dim, out_dim, **kwargs):
        super(MeanPooling, self).__init__()
        self.lin = nn.Linear(emb_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, padding_mask):
        """
        Applies mean pooling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embedding_dim).
            padding_mask (torch.Tensor): Boolean mask of shape (batch_size, seq_len) indicating padded positions.

        Returns:
            torch.Tensor: Pooled tensor of shape (batch_size, embedding_dim).
        """

        z = x * (~padding_mask.unsqueeze(2).expand(x.size()))
        z = z.sum(1) / (~padding_mask).sum(1, keepdim=True)

        return self.lin(z)


class CLSPooling(nn.Module):
    def __init__(self, emb_dim, out_dim, **kwargs):
        super(CLSPooling, self).__init__()
        self.lin = nn.Linear(emb_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, padding_mask=None):
        """
        Applies CLS pooling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embedding_dim).
            padding_mask (torch.Tensor, optional): Boolean mask of shape (batch_size, seq_len) indicating padded positions.

        Returns:
            torch.Tensor: Pooled tensor of shape (batch_size, embedding_dim).
        """

        return self.lin(x[:, 0])


class AttentivePooling(nn.Module):
    def __init__(self, emb_dim, out_dim, **kwargs):
        super(AttentivePooling, self).__init__()
        self.attn = nn.Linear(emb_dim, 1)
        self.lin = nn.Linear(emb_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.attn.weight)
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, padding_mask):
        """
        Applies attentive pooling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embedding_dim).
            padding_mask (torch.Tensor): Boolean mask of shape (batch_size, seq_len) indicating padded positions.

        Returns:
            torch.Tensor: Pooled tensor of shape (batch_size, embedding_dim).
        """

        attn_weights = self.attn(x).squeeze(-1)  # (batch_size, seq_len)
        attn_weights = attn_weights.masked_fill(padding_mask, float('-inf'))  # float('-inf')
        attn_weights = torch.softmax(attn_weights, dim=1)

        pooled_output = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch_size, emb_dim)

        return self.lin(pooled_output)
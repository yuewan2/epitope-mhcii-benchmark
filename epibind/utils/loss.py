import torch
import torch.nn.functional as F


def consistency_loss_with_margin(el_logits, ba_logits, margin=0):
    batch_size = el_logits.size(0)

    el_diff = el_logits.unsqueeze(0) - el_logits.unsqueeze(1)
    ba_diff = ba_logits.unsqueeze(0) - ba_logits.unsqueeze(1)

    mask = torch.triu(torch.ones((batch_size, batch_size), device=el_logits.device), diagonal=1)

    el_diff = el_diff[mask == 1]
    ba_diff = ba_diff[mask == 1]

    sign_product = el_diff * ba_diff

    loss = F.relu(margin - sign_product).mean()

    return loss

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class DrugAwareDataset(Dataset):
    """Dataset yielding (features, target_ln_ic50, integer_drug_id) for within-drug RankNet training."""

    def __init__(self, X, y, drug_ids):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32).view(-1, 1)
        self.drug_ids = torch.as_tensor(drug_ids, dtype=torch.long).view(-1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.drug_ids[idx]


def compute_within_drug_ranknet_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    drug_ids: torch.Tensor,
    sigma: float = 1.0,
    max_pairs_per_drug: int = 256,
) -> torch.Tensor:
    """
    Computes RankNet pairwise logistic loss strictly *within* each drug, aggregating
    pairwise losses per drug first before averaging across drugs.

    Cross-drug pairs are never formed, preventing inter-drug baseline potency shifts
    from dominating ranking gradients.
    """
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)
    drugs_flat = drug_ids.view(-1)

    if preds_flat.numel() < 2:
        return preds_flat.sum() * 0.0

    per_drug_losses: list[torch.Tensor] = []
    for d_id in torch.unique(drugs_flat):
        mask = drugs_flat == d_id
        if int(mask.sum().item()) < 2:
            continue

        p_d = preds_flat[mask]
        y_d = targets_flat[mask]
        n = p_d.numel()

        # Upper-triangular unique pairs (i < j) within this drug
        idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=p_d.device)
        if idx_i.numel() == 0:
            continue

        if max_pairs_per_drug > 0 and idx_i.numel() > max_pairs_per_drug:
            perm = torch.randperm(idx_i.numel(), device=p_d.device)[:max_pairs_per_drug]
            idx_i = idx_i[perm]
            idx_j = idx_j[perm]

        dy = y_d[idx_i] - y_d[idx_j]
        valid = dy != 0
        if not bool(valid.any().item()):
            continue

        dy = dy[valid]
        dp = p_d[idx_i[valid]] - p_d[idx_j[valid]]

        # RankNet target probability: 1 if y_i > y_j, 0 if y_i < y_j
        target_prob = (dy > 0).to(dtype=dp.dtype)
        drug_loss = F.binary_cross_entropy_with_logits(sigma * dp, target_prob)
        per_drug_losses.append(drug_loss)

    if not per_drug_losses:
        return preds_flat.sum() * 0.0

    return torch.stack(per_drug_losses).mean()


def compute_combined_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    drug_ids: torch.Tensor,
    ranking_weight: float = 0.5,
    ranknet_sigma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combines MSE regression loss with within-drug RankNet loss."""
    mse_loss = nn.functional.mse_loss(preds.view(-1), targets.view(-1))
    if ranking_weight <= 0:
        zero = mse_loss.new_zeros(())
        return mse_loss, mse_loss, zero
    rank_loss = compute_within_drug_ranknet_loss(preds, targets, drug_ids, sigma=ranknet_sigma)
    total = mse_loss + ranking_weight * rank_loss
    return total, mse_loss, rank_loss

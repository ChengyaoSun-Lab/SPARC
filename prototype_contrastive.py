import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

"""Prototype-based multi-modal contrastive learning (SwAV / ProtoNCE style).

Key components:
1. Learnable prototype matrix (num_prototypes x dim)
2. Online assignment with Sinkhorn-Knopp to obtain balanced codes per modality
3. Swapped prediction loss: use assignments from modality A as targets for modality B's prototype prediction.

We treat each available modality projection (e.g. z_spatial, z_feature, z_image) as a different view.
For M modalities we form all ordered pairs (i -> j) with i != j.
Loss for one direction:
    target_codes = stopgrad( sinkhorn(logits_i) )  # logits_i = z_i @ prototypes^T / temperature
    pred_j = log_softmax(logits_j, dim=1)
    L_{i->j} = - ( target_codes * pred_j ).sum(dim=1).mean()
Total loss = average of all directional losses (optionally weighted per pair).
"""


@torch.no_grad()
def sinkhorn(logits: torch.Tensor, n_iters: int = 3, epsilon: float = 0.05) -> torch.Tensor:
    """Compute balanced assignments via Sinkhorn-Knopp.

    Args:
        logits: (N, K) similarity logits (before softmax) between samples and prototypes.
        n_iters: number of Sinkhorn iterations.
        epsilon: temperature for the exponential before normalization (separate from contrastive temperature).
    Returns:
        Q: (N, K) row-stochastic matrix (rows sum to 1) representing soft codes.
    """
    # Following SwAV: operate on transpose for column / row normalization
    # Use max subtraction for numerical stability
    logits = logits / epsilon
    logits = logits - torch.max(logits, dim=1, keepdim=True)[0]
    Q = torch.exp(logits).t()  # (K, N)
    K, N = Q.shape
    # Prevent numerical issues
    Q = Q / (Q.sum())
    for _ in range(n_iters):
        # Normalize rows
        Q = Q / (Q.sum(dim=1, keepdim=True) + 1e-12)
        Q = Q / K
        # Normalize columns
        Q = Q / (Q.sum(dim=0, keepdim=True) + 1e-12)
        Q = Q / N
    Q = Q * N  # Make columns sum to 1
    return (Q.t()).contiguous()  # (N, K)


def _pair_key(a: str, b: str) -> str:
    return f"{a}->{b}"


def multi_modal_prototype_contrastive_loss(
    contrastive_outputs: Dict[str, torch.Tensor],
    prototypes: torch.nn.Parameter,
    temperature: float = 0.1,
    sinkhorn_iters: int = 3,
    sinkhorn_epsilon: float = 0.05,
    pair_weights: Dict[str, float] | None = None,
    normalize: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute prototype-based swapped prediction loss across modalities.

    Args:
        contrastive_outputs: dict of modality name -> projected embedding (N, dim)
        prototypes: nn.Parameter (K, dim)
        temperature: softmax temperature for prototype prediction
        sinkhorn_iters: iterations for Sinkhorn assignment
        sinkhorn_epsilon: epsilon used inside sinkhorn exponential
        pair_weights: optional weights for each directed pair (key format 'a->b')
        normalize: whether to L2-normalize embeddings & prototypes
    Returns:
        total_loss, details dict with per-pair losses
    """
    modalities = list(contrastive_outputs.keys())
    if len(modalities) < 2:
        zero = prototypes.new_tensor(0.0)
        return zero, {}

    # Ensure prototypes normalized if requested
    proto = prototypes
    if normalize:
        proto = F.normalize(proto, p=2, dim=1)

    # Precompute logits and assignments per modality
    logits_dict = {}
    code_dict = {}
    for m in modalities:
        z = contrastive_outputs[m]
        if normalize:
            z = F.normalize(z, p=2, dim=1)
        logits = (z @ proto.t()) / temperature  # (N, K)
        logits_dict[m] = logits
        # Balanced assignments (no grad)
        codes = sinkhorn(logits.detach(), n_iters=sinkhorn_iters, epsilon=sinkhorn_epsilon)
        code_dict[m] = codes

    losses = {}
    total = prototypes.new_tensor(0.0)
    num_pairs = 0
    for i, src in enumerate(modalities):
        for j, dst in enumerate(modalities):
            if i == j:
                continue
            target_codes = code_dict[src]  # (N, K)
            pred_logits = logits_dict[dst]  # (N, K)
            log_probs = F.log_softmax(pred_logits, dim=1)
            pair_loss = -(target_codes * log_probs).sum(dim=1).mean()
            key = _pair_key(src, dst)
            weight = pair_weights.get(key, 1.0) if pair_weights else 1.0
            losses[key] = pair_loss.item()
            total = total + weight * pair_loss
            num_pairs += 1

    if num_pairs > 0:
        total = total / num_pairs  # average over pairs (after weighting)
    return total, losses


class PrototypeManager(nn.Module):
    """Simple container for learnable prototypes.

    Keeps prototypes L2-normalized during forward if desired.
    """
    def __init__(self, num_prototypes: int, dim: int, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
        weight = torch.randn(num_prototypes, dim)
        weight = F.normalize(weight, p=2, dim=1)
        self.prototypes = nn.Parameter(weight)

    def forward(self):  # returns (K, dim)
        if self.normalize:
            return F.normalize(self.prototypes, p=2, dim=1)
        return self.prototypes

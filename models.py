from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import GraphConvolution


class Discriminator(nn.Module):
    """简单的判别器网络，用于对抗训练场景。"""

    def __init__(self, nhid2: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(nhid2, nhid2 // 2),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(dropout),
            nn.Linear(nhid2 // 2, nhid2 // 4),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(dropout),
            nn.Linear(nhid2 // 4, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class GCN(nn.Module):
    """两层图卷积网络。"""

    def __init__(self, nfeat: int, nhid: int, out: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, out)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return self.gc2(x, adj)


class Decoder(nn.Module):
    """针对计数型数据（如scRNA-seq）的解码器。"""

    def __init__(self, nfeat: int, nhid1: int, nhid2: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(nhid2, nhid1),
            nn.BatchNorm1d(nhid1),
            nn.ReLU(),
        )
        self.pi = nn.Linear(nhid1, nfeat)
        self.disp = nn.Linear(nhid1, nfeat)
        self.mean = nn.Linear(nhid1, nfeat)

    @staticmethod
    def _disp_act(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(F.softplus(x), 1e-4, 1e4)

    @staticmethod
    def _mean_act(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.exp(x), 1e-5, 1e6)

    def forward(self, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.shared(emb)
        pi = torch.sigmoid(self.pi(h))
        disp = self._disp_act(self.disp(h))
        mean = self._mean_act(self.mean(h))
        return pi, disp, mean


class Attention(nn.Module):
    """基础注意力层，保留以保持兼容性。"""

    def __init__(self, in_size: int, hidden_size: int = 16) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.project(z)
        beta = torch.softmax(weights, dim=1)
        return (beta * z).sum(1), beta


class SPARC(nn.Module):
    """SPARC 主模型：仅支持基因与空间模态，不使用图像特征。"""

    def __init__(
        self,
        nfeat: int,
        nhid1: int,
        nhid2: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.spatial_gcn = GCN(nfeat, nhid1, nhid2, dropout)
        self.feature_gcn = GCN(nfeat, nhid1, nhid2, dropout)
        self.decoder = Decoder(nfeat, nhid1, nhid2)

        self.att = Attention(nhid2)

        self.mlp = nn.Sequential(
            nn.Linear(nhid2, nhid2),
            nn.Dropout(dropout * 0.5),
        )

    def forward(
        self,
        x: torch.Tensor,
        sadj: torch.Tensor,
        fadj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        emb_spatial = self.spatial_gcn(x, sadj)
        emb_feature = self.feature_gcn(x, fadj)

        contrastive_outputs = {
            "z_spatial": F.normalize(emb_spatial, p=2, dim=1),
            "z_feature": F.normalize(emb_feature, p=2, dim=1),
        }

        emb_stack = torch.stack([emb_spatial, emb_feature], dim=1)
        emb, att_weights = self.att(emb_stack)
        emb = self.mlp(emb)
        pi, disp, mean = self.decoder(emb)

        return emb, pi, disp, mean, contrastive_outputs, att_weights


__all__ = [
    "Attention",
    "Decoder",
    "Discriminator",
    "GCN",
    "SPARC",
]

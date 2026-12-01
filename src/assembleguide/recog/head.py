"""인식 헤드: 고정 백본 특징 → 레고 구분용 작은 임베딩. 메트릭 러닝으로 한 번만 학습한다.

분류기와 달리 출력이 클래스 수가 아니라 임베딩 벡터라서, 새 블록은 재학습 없이 등록만 한다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from assembleguide.recog.fewshot import prototypes


class EmbeddingHead(nn.Module):
    """완전연결 2층 MLP. 백본 특징(in_dim) → L2 정규화된 임베딩(out_dim)."""

    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) → (B, out_dim), L2 정규화."""
        return F.normalize(self.net(x), dim=-1)


def prototypical_loss(
    support: torch.Tensor,
    support_y: torch.Tensor,
    query: torch.Tensor,
    query_y: torch.Tensor,
    n_way: int,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, float]:
    """한 판(에피소드)의 손실과 정확도. 같은 블록끼리 가깝게, 다른 블록끼리 멀게."""
    protos = prototypes(support, support_y, n_way)
    logits = query @ protos.T / temperature
    loss = F.cross_entropy(logits, query_y)
    acc = (logits.argmax(1) == query_y).float().mean().item()
    return loss, acc

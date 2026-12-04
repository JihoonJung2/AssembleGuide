"""인식 헤드: 고정 백본 특징 → 레고 구분용 작은 임베딩. 메트릭 러닝으로 한 번만 학습한다.

분류기와 달리 출력이 클래스 수가 아니라 임베딩 벡터라서, 새 블록은 재학습 없이 등록만 한다.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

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


HEAD_ARGS = ("hidden", "out_dim", "dropout")


def save_head(head: EmbeddingHead, in_dim: int, args: dict, path) -> None:
    """헤드 가중치 + 구조 설정(숫자만) 저장."""
    cfg = {k: args[k] for k in HEAD_ARGS}
    torch.save({"state_dict": head.state_dict(), "in_dim": in_dim, "args": cfg}, path)


class _PathAsStr:
    """예전 체크포인트의 경로 객체(PosixPath 등)를 문자열로 읽기 위한 대체 클래스."""

    def __new__(cls, *parts):
        return "/".join(str(p) for p in parts)


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pathlib"):
            return _PathAsStr
        return super().find_class(module, name)


class _legacy_pickle:  # noqa: N801  torch.load 의 pickle_module 자리
    Unpickler = _LegacyUnpickler
    load = pickle.load


def fetch_head(path, hub: dict | None = None, backbone: str | None = None) -> Path:
    """헤드 파일 준비: 없으면 HF 저장소(hub.repo_id)에서 받고, hub.md5 가 있으면 같은 파일인지 확인.

    hub = configs/default.yaml 의 recog.head_hub ({repo_id, md5: {백본: md5}}). 없으면 경로만 확인.
    """
    path = Path(path)
    if not path.exists():
        if not hub:
            raise FileNotFoundError(f"헤드 파일 없음: {path} (recog.head_hub 설정도 없음)")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 (받을 때만 필요)

        path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(hub["repo_id"], path.name, local_dir=path.parent)
        print(f"[head] {hub['repo_id']} 에서 받음 → {path}")
    want = (hub or {}).get("md5", {}).get(backbone)
    if want:
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"헤드 파일이 설정과 다름: {path} md5 {got} != {want}")
    return path


def load_head(path, device: str | torch.device = "cpu") -> EmbeddingHead:
    """저장된 헤드 불러오기 (eval 모드). 경로 객체가 든 예전 파일도 읽는다(우리가 만든 파일만)."""
    try:
        ck = torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError:
        ck = torch.load(path, map_location=device, weights_only=False, pickle_module=_legacy_pickle)
    a = ck["args"]
    head = EmbeddingHead(ck["in_dim"], a["hidden"], a["out_dim"], a["dropout"]).to(device)
    head.load_state_dict(ck["state_dict"])
    return head.eval()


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

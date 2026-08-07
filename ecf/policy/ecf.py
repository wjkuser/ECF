"""Pure, backend-independent Entropy-Based Candidate Filter policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class CandidateProbe:
    rank: int
    h_blank: float
    h_joint: float
    page_id: Optional[int] = None
    retrieval_score: Optional[float] = None

    @property
    def gain(self) -> float:
        return self.h_blank - self.h_joint


@dataclass(frozen=True)
class ECFDecision:
    selected_rank: int
    selected_page_id: Optional[int]
    admitted: bool
    reason: str
    probes: tuple[CandidateProbe, ...]


def select_evidence(
    *,
    h_top1: float,
    probes: Iterable[CandidateProbe],
    gain_threshold: float = 0.0,
) -> ECFDecision:
    """Select top-1 alone or top-1 plus one candidate from a ranked pool.

    Rank 2 is the admission anchor. If it does not improve over its matched
    blank control, no lower-ranked candidate is considered. Once admitted,
    rank ``j >= 3`` replaces rank 2 only when ``G_j > G_2`` and
    ``H(top1+j) < H(top1)``. Among passing candidates, the largest gain wins.
    """
    ordered = tuple(sorted(probes, key=lambda item: item.rank))
    if not ordered:
        return ECFDecision(1, None, False, "k=1", ordered)
    top2 = next((probe for probe in ordered if probe.rank == 2), None)
    if top2 is None:
        raise ValueError("ECF candidate probes must include rank 2.")
    if top2.gain <= gain_threshold:
        return ECFDecision(1, None, False, "G2<=threshold", ordered)

    selected = top2
    for probe in ordered:
        if probe.rank < 3:
            continue
        if probe.gain > top2.gain and probe.h_joint < h_top1 and probe.gain > selected.gain:
            selected = probe
    reason = (
        "default_top2" if selected.rank == 2 else f"G{selected.rank}>G2_and_H1{selected.rank}<H1"
    )
    return ECFDecision(selected.rank, selected.page_id, True, reason, ordered)

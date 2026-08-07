from ecf.policy.ecf import CandidateProbe, select_evidence


def probe(rank: int, gain: float, joint: float = 2.0) -> CandidateProbe:
    return CandidateProbe(rank=rank, h_blank=joint + gain, h_joint=joint, page_id=rank * 10)


def test_k1_uses_top1() -> None:
    decision = select_evidence(h_top1=3.0, probes=[])
    assert decision.selected_rank == 1
    assert not decision.admitted


def test_k2_rejects_nonpositive_gain() -> None:
    decision = select_evidence(h_top1=3.0, probes=[probe(2, 0.0)])
    assert decision.selected_rank == 1


def test_top2_failure_blocks_lower_ranks() -> None:
    decision = select_evidence(h_top1=3.0, probes=[probe(2, -0.1), probe(3, 2.0)])
    assert decision.selected_rank == 1


def test_lower_rank_requires_relative_and_absolute_checks() -> None:
    decision = select_evidence(
        h_top1=2.5,
        probes=[probe(2, 0.2, 2.0), probe(3, 0.4, 2.6), probe(4, 0.3, 2.1)],
    )
    assert decision.selected_rank == 4
    assert decision.selected_page_id == 40

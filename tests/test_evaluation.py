from job_rag_backend.services.evaluation import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k():

    retrieved = [1, 3, 5]

    relevant = {1, 2}

    score = precision_at_k(
        retrieved,
        relevant,
        k=3,
    )

    assert score == 1 / 3


def test_recall_at_k():

    retrieved = [1, 3, 5]

    relevant = {1, 2}

    score = recall_at_k(
        retrieved,
        relevant,
        k=3,
    )

    assert score == 0.5


def test_reciprocal_rank():

    retrieved = [7, 3, 9, 2]

    relevant = {3, 2}

    score = reciprocal_rank(
        retrieved,
        relevant,
    )

    assert score == 0.5

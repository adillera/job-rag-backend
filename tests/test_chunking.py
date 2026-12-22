from job_rag_backend.services.chunking import create_chunks


def test_create_chunks_splits_sentences():

    text = "Developed a fleet management application. Implemented vehicle tracking."

    chunks = create_chunks(text)

    assert len(chunks) == 2

    assert chunks[0] == ("Developed a fleet management application")

    assert chunks[1] == "Implemented vehicle tracking"


def test_create_chunks_removes_empty_chunks():

    text = "First sentence. . Second sentence."

    chunks = create_chunks(text)

    assert chunks == ["First sentence", "Second sentence"]


def test_create_chunks_with_empty_string():

    chunks = create_chunks("")

    assert chunks == []

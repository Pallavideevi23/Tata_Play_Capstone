"""Public policy retrieval and grounded-answer helpers."""
from scripts.part_d import build_collection, retrieve as _retrieve, answer_policy

_STORE=None


def _get_store():
    """Create the in-memory policy collection on first use."""
    global _STORE
    if _STORE is None:
        _STORE=build_collection()
    return _STORE


def retrieve(query,k=3):
    """Return source, cosine similarity and text for the top policy chunks."""
    _,collection,embedder=_get_store()
    return [{key:item[key] for key in ("source","similarity","text")} for item in _retrieve(collection,embedder,query,k)]


def answer(question):
    """Return a policy-grounded answer and the source filenames used."""
    _,collection,embedder=_get_store()
    response,sources,_=answer_policy(collection,embedder,question,threshold=.32,grounded=True)
    return response,sources

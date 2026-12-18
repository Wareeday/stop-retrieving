import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from stopret.bm25 import BM25, tokenize

DOCS = [
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "Paris is the capital and most populous city of France.",
    "Gustave Eiffel was a French civil engineer who designed the tower.",
    "The Statue of Liberty was designed by Frederic Bartholdi in France.",
    "Mount Everest is the highest mountain above sea level.",
    "The tower was completed in 1889 for the World's Fair held in Paris.",
]


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Tower of Paris!") == ["tower", "paris"]


def test_scores_match_rank_bm25():
    toks = [tokenize(d) for d in DOCS]
    ours = BM25(toks)
    ref = BM25Okapi(toks)  # same defaults: k1=1.5, b=0.75, epsilon=0.25
    for query in ["who designed the Eiffel tower", "Paris France tower tower", "everest"]:
        q = tokenize(query)
        np.testing.assert_allclose(ours.scores(q), ref.get_scores(q), rtol=1e-9, atol=1e-9)


def test_unknown_terms_are_ignored():
    bm25 = BM25([tokenize(d) for d in DOCS])
    assert np.all(bm25.scores(["zzzunknown"]) == 0)
    assert bm25.max_possible(["zzzunknown"]) == 0


@pytest.mark.parametrize(("name", "value"), [
    ("k1", -1), ("k1", np.nan), ("k1", np.inf),
    ("b", -0.1), ("b", 1.1), ("b", np.nan),
    ("epsilon", -1), ("epsilon", np.nan), ("epsilon", np.inf),
])
def test_invalid_parameters_are_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        BM25([["cat"], ["dog"]], **{name: value})


@pytest.mark.parametrize("b", [0, 1])
def test_parameter_boundaries_are_accepted(b):
    bm25 = BM25([["cat"], ["dog"], ["mouse"]], k1=0, b=b, epsilon=0)
    assert np.isfinite(bm25.scores(["cat"])).all()

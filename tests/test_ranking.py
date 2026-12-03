import pytest

from review_sentiment.ranking import NEGATIVE, POSITIVE, label_from_probability, rank_reviews, summarize


def test_bad_reviews_are_ranked_first():
    texts = ["fine", "awful", "great", "bad", "meh"]
    p_neg = [0.30, 0.97, 0.05, 0.80, 0.55]
    ranked = rank_reviews(texts, p_neg)
    assert [r.text for r in ranked] == ["awful", "bad", "meh", "fine", "great"]
    assert [r.rank for r in ranked] == [1, 2, 3, 4, 5]
    assert [r.label for r in ranked] == [NEGATIVE, NEGATIVE, NEGATIVE, POSITIVE, POSITIVE]


def test_every_negative_precedes_every_positive_with_custom_threshold():
    ranked = rank_reviews(["a", "b", "c"], [0.35, 0.10, 0.45], threshold=0.4)
    assert [r.label for r in ranked] == [NEGATIVE, POSITIVE, POSITIVE]
    assert ranked[0].text == "c"


def test_confidence_and_probabilities():
    [neg, pos] = rank_reviews(["x", "y"], [0.9, 0.2])
    assert neg.confidence == pytest.approx(0.9) and neg.p_positive == pytest.approx(0.1)
    assert pos.confidence == pytest.approx(0.8)


def test_ties_keep_input_order_and_meta_travels():
    ranked = rank_reviews(["first", "second"], [0.7, 0.7], metas=[{"id": 1}, {"id": 2}])
    assert [r.meta["id"] for r in ranked] == [1, 2]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        rank_reviews(["a"], [0.1, 0.2])
    with pytest.raises(ValueError):
        rank_reviews(["a"], [0.1], metas=[{}, {}])


def test_label_threshold_boundary():
    assert label_from_probability(0.5) == NEGATIVE
    assert label_from_probability(0.4999) == POSITIVE


def test_summarize():
    ranked = rank_reviews(["a", "b", "c", "d"], [0.9, 0.8, 0.1, 0.2])
    assert summarize(ranked) == {"total": 4, "negative": 2, "positive": 2, "negative_share": 0.5}
    assert summarize([])["negative_share"] == 0.0

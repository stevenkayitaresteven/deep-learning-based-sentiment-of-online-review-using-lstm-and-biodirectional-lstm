"""Deep-learning sentiment analysis of online reviews with LSTM and BiLSTM.

The package trains two recurrent classifiers (a unidirectional LSTM and a
bidirectional LSTM) on customer reviews, then uses them to label new reviews
as positive or negative and rank them so the negative ones come first.
"""

from .ranking import RankedReview, rank_reviews

__all__ = ["RankedReview", "rank_reviews"]
__version__ = "1.0.0"

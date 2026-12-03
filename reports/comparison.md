# LSTM vs BiLSTM on Yelp reviews

Scores on 38,000 held-out Yelp test reviews the models never saw during training.

| Metric | LSTM | BiLSTM |
|---|---:|---:|
| Test accuracy | 93.72% | 94.13% |
| Macro F1 | 0.9372 | 0.9413 |
| ROC-AUC | 0.9841 | 0.9858 |
| Negative-review precision | 93.44% | 93.85% |
| Negative-review recall | 94.05% | 94.46% |
| Negative-first ranking AP | 0.9840 | 0.9855 |
| Trainable parameters | 3,464,321 | 3,859,713 |
| Epochs run | 3 | 3 |
| Training time (CPU) | 15.3 min | 30.4 min |
| Inference speed | 2,096 reviews/s | 742 reviews/s |

*Negative-first ranking AP* is the average precision of sorting reviews by P(negative): 1.0 would mean every truly bad review is ranked above every good one.

![Training curves](training_curves.png)

![Confusion matrices](confusion_matrices.png)

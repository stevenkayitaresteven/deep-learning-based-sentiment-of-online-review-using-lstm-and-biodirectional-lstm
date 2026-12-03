# Deep-Learning Sentiment Analysis of Online Reviews (LSTM & BiLSTM)

A complete system that reads customer reviews, detects whether each one is **positive or negative** with
a deep-learning model built in **PyTorch**, and **puts the bad reviews on top** so they are seen and handled first.

Two recurrent neural networks are trained and compared on real Yelp reviews:

* **LSTM**: reads each review left to right.
* **BiLSTM** (bidirectional LSTM): reads each review in both directions.

The trained models are included in [`models/`](models/), so the web app and the ranking tool work right after installing the requirements.

![Review Radar web app: reviews labelled by the BiLSTM, negative reviews first](docs/app_screenshot.png)

## Results

Both models were scored on the **38,000 held-out Yelp test reviews** they never saw during training.

| Metric | LSTM | BiLSTM |
|---|---:|---:|
| Test accuracy | 93.72% | **94.13%** |
| Macro F1 | 0.9372 | **0.9413** |
| ROC-AUC | 0.9841 | **0.9858** |
| Negative reviews caught (recall) | 94.05% | **94.46%** |
| Precision when flagging a review negative | 93.44% | **93.85%** |
| Negative-first ranking quality (average precision) | 0.9840 | **0.9855** |
| Trainable parameters | 3.46 M | 3.86 M |
| Training time, 3 epochs on CPU | 15.3 min | 30.4 min |
| Inference speed (CPU) | ~2,100 reviews/s | ~740 reviews/s |

* **The BiLSTM is the better model on every quality metric**, so it is the default in the app and the CLI.
  It catches 78 more of the 19,000 negative test reviews than the LSTM and raises 78 fewer false alarms.
* The LSTM is about 2× faster to train and about 3× faster at inference, for 0.4 points less accuracy:
  a reasonable choice when speed matters more.
* *Ranking quality* is the average precision of sorting reviews by P(negative). At 0.986, almost every truly
  bad review lands above every good one, which is what "bad reviews on top" needs.
* Both models get all 16 demo reviews right, including the tricky *"Not bad at all!"* (positive) and
  *"I really wanted to love this place, but…"* (negative).

Both models were trained at the same time on a 4-core CPU (2 threads each), so the training times include some contention.
Full details: [reports/comparison.md](reports/comparison.md) and the per-model `reports/*_metrics.json` files.

![Validation accuracy and training loss per epoch](reports/training_curves.png)

![Confusion matrices on the 38,000 test reviews](reports/confusion_matrices.png)

---

## What the system does

| Part | What it gives you |
|---|---|
| **Web app** (`app/`) | A review page where customers post reviews. Every review is labelled *Negative* or *Positive* with a confidence score, and the list is sorted with **bad reviews first**. It shows the share of negative reviews, lets you switch between LSTM and BiLSTM, and ranks reviews pasted from other sites. |
| **REST API** (`/api/...`) | The same features for other programs: post a review, list ranked reviews, or rank a batch. Interactive docs at `/docs`. |
| **Command-line ranking** (`review_sentiment.rank`) | Ranks a CSV or text file of reviews and writes a CSV with `rank, sentiment, p_negative, p_positive, confidence`; row 1 is the worst review. |
| **Training & evaluation** (`review_sentiment.train`, `.evaluate`, `.compare`) | Reproduces the models, the metrics and the charts in [`reports/`](reports/). |

---

## Quick start

```bash
git clone https://github.com/stevenkayitaresteven/deep-learning-based-sentiment-of-online-review-using-lstm-and-biodirectional-lstm.git
cd deep-learning-based-sentiment-of-online-review-using-lstm-and-biodirectional-lstm
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Run the review web app

```bash
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The page starts with 16 demo reviews of a fictional restaurant
([`data/sample_reviews.csv`](data/sample_reviews.csv)); new reviews are saved in `data/reviews.db`.
API documentation is at <http://127.0.0.1:8000/docs>.

### 2. Rank a file of reviews (bad reviews first)

```bash
python -m review_sentiment.rank data/sample_reviews.csv --text-column review --output ranked_reviews.csv
```

```bash
python -m review_sentiment.rank --text "Loved the food, friendly staff!" --text "Cold food and a rude waiter. Never again."
```

Use `--model lstm` to rank with the LSTM instead of the BiLSTM (the default).

### 3. Use it from Python

```python
from review_sentiment.predictor import ReviewSentimentPredictor

predictor = ReviewSentimentPredictor.from_name("bilstm")
for r in predictor.rank(["Amazing service!", "The room was dirty and the staff ignored us."]):
    print(r.rank, r.label, f"{r.confidence:.1%}", r.text)
# 1 negative 99.5% The room was dirty and the staff ignored us.
# 2 positive 99.9% Amazing service!
```

### 4. Call the API

```bash
# All stored reviews, bad reviews first
curl "http://127.0.0.1:8000/api/reviews?model=bilstm"

# Post a new review: it is stored, classified, and placed in the ranking
curl -X POST http://127.0.0.1:8000/api/reviews \
     -H "Content-Type: application/json" \
     -d '{"author": "Jane", "text": "Waited an hour and the order was wrong."}'

# Rank reviews from anywhere without storing them
curl -X POST http://127.0.0.1:8000/api/analyze \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Great stay!", "Broken shower, noisy room."], "model": "lstm"}'
```

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/reviews?model=&sentiment=all\|negative\|positive` | Stored reviews, labelled and ranked bad-first, plus counts |
| `POST` | `/api/reviews` | Store and classify a new review |
| `POST` | `/api/analyze` | Classify and rank up to 500 reviews without storing them |
| `GET` | `/api/models` | Available models and their test scores |
| `GET` | `/health` | Status check |

---

## How it works

```mermaid
flowchart LR
    A[Review text] --> B[Clean & tokenize]
    B --> C[Token ids<br/>25k-word vocabulary]
    C --> D[Embedding<br/>128-d]
    D --> E[2-layer LSTM or BiLSTM<br/>128 hidden units]
    E --> F[Final hidden state]
    F --> G[Linear + sigmoid]
    G --> H["P(positive), P(negative) = 1 - P(positive)"]
    H --> I[Rank: negative first,<br/>most negative at the top]
```

1. **Pre-processing** ([`data.py`](review_sentiment/data.py)): lowercase, strip HTML/URLs, split into words while keeping
   contractions such as *don't* and the punctuation *!* and *?*. Words are mapped to ids from a 25,000-word vocabulary built
   from training reviews only; rare words become `<unk>`. Reviews are cut to 256 tokens (87% of reviews fit entirely).
2. **Model** ([`model.py`](review_sentiment/model.py)): `Embedding → 2-layer (Bi)LSTM → dropout → Linear`.
   Padding never affects a prediction: the forward LSTM's state is read at each review's real last word, and the backward
   LSTM reads each review reversed *within its own length*, so it also starts at a real word. This gives exactly the same
   result as PyTorch's `PackedSequence` (a test checks it) but runs **about 13× faster on CPU**, because packed sequences
   of different lengths cannot use PyTorch's fast oneDNN LSTM kernel.
3. **Training** ([`train.py`](review_sentiment/train.py)): binary cross-entropy, Adam (lr 2e-3, halved when validation loss
   stops improving), gradient clipping at 5, dropout 0.3, early stopping, and length-bucketed batches to cut padding.
4. **Ranking** ([`ranking.py`](review_sentiment/ranking.py)): every review predicted negative (P(negative) ≥ 0.5) is placed
   above every positive review; inside each group reviews are sorted by P(negative), highest first.

### LSTM vs BiLSTM in one picture

At each word $x_t$ an LSTM updates a memory cell $c_t$ through three gates, which is what lets it carry
information such as a "not" across many words without the gradient vanishing:

$$
\begin{aligned}
f_t &= \sigma(W_f[h_{t-1}, x_t] + b_f) && \text{forget gate}\\
i_t &= \sigma(W_i[h_{t-1}, x_t] + b_i) && \text{input gate}\\
o_t &= \sigma(W_o[h_{t-1}, x_t] + b_o) && \text{output gate}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tanh(W_c[h_{t-1}, x_t] + b_c)\\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

* The **LSTM** classifies from $h_T$, the state after the last word, so it has to remember the start of a long review until the end.
* The **BiLSTM** runs a second LSTM from the last word back to the first and classifies from $[\overrightarrow{h}_T ; \overleftarrow{h}_1]$.
  Both the beginning and the end of the review are close to the classifier, at the cost of about twice the recurrent computation.

---

## Train the models yourself

```bash
python -m review_sentiment.train --model lstm      # downloads the Yelp data (~166 MB) on first run
python -m review_sentiment.train --model bilstm
python -m review_sentiment.compare                 # writes reports/comparison.md and the charts
```

Each run saves `models/<model>.pt` (weights, vocabulary and settings in one file) and writes
`reports/<model>_metrics.json`, `reports/<model>_history.json` and a training log.
Every hyperparameter is a flag, for example `--train-samples 560000 --epochs 6 --hidden-dim 256`
(`python -m review_sentiment.train --help` lists them all). A GPU is not required: the included models were trained on a 4-core CPU.

To re-score a checkpoint on the full test set:

```bash
python -m review_sentiment.evaluate --model bilstm
```

### Dataset

[Yelp Review Polarity](https://arxiv.org/abs/1509.01626) (Zhang, Zhao & LeCun, 2015), built from the Yelp Dataset Challenge 2015:
560,000 training and 38,000 test reviews, half negative (1–2 stars) and half positive (4–5 stars).
The included models were trained on a balanced random sample of 100,000 training reviews (90,000 for training, 10,000 for validation)
and evaluated on the full, untouched 38,000-review test set. The dataset is subject to Yelp's dataset terms of use.

---

## Project structure

```
├── app/
│   ├── main.py               FastAPI app: review storage (SQLite), ranking API, serves the page
│   └── static/index.html     Customer review page (negative reviews on top)
├── review_sentiment/
│   ├── config.py             Paths and hyperparameters
│   ├── data.py               Download, cleaning, tokenizer, vocabulary, batching
│   ├── model.py              LSTM / BiLSTM model and checkpoint save/load
│   ├── train.py              Training loop with early stopping + test evaluation
│   ├── evaluate.py           Accuracy, F1, ROC-AUC, confusion matrix, ranking quality
│   ├── compare.py            LSTM vs BiLSTM table and charts
│   ├── predictor.py          Inference wrapper used by the app and CLI
│   ├── ranking.py            "Bad reviews first" ranking rule
│   └── rank.py               Command-line ranking tool
├── models/                   Trained checkpoints (lstm.pt, bilstm.pt)
├── reports/                  Metrics, training logs, charts, comparison.md
├── data/sample_reviews.csv   Demo reviews for the web app
├── docs/app_screenshot.png   Screenshot of the web app
└── tests/                    Unit and API tests (pytest)
```

## Tests

```bash
pytest
```

The tests train a tiny BiLSTM on synthetic sentences in a few seconds, so they need neither the dataset nor the full models.
They check the tokenizer, that padding does not change predictions, checkpoint save/load, that both models can learn,
the bad-reviews-first ranking rule, the CLI, and every API endpoint.

## Ideas for extending it

* Start from pre-trained word vectors (GloVe, fastText) instead of a randomly initialised embedding.
* Add an attention layer over all LSTM states rather than using only the final state.
* Add a *neutral* class (3-star reviews) or predict the star rating directly.
* Compare with a fine-tuned Transformer (DistilBERT / RoBERTa) to see how much accuracy pre-training adds.
* Aspect-based sentiment: find *what* customers complain about (food, service, price, cleanliness).

## License

MIT; see [LICENSE](LICENSE).

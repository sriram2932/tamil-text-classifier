# Tamil Text Classifier

I work in Tamil every day. I write in it, I teach in it, and I evaluate AI models in it. So I wanted a small classifier that reads a Tamil sentence and says what it is about. This one sorts sentences into six topics: construction, education, food, health, sports and technology.

It trains two models and compares them honestly instead of assuming one is best: a TF-IDF plus logistic regression baseline, and a small PyTorch neural net. On a dataset this small, the simple model wins. The repo says so plainly.

## Results

These are the real numbers from running `train` on the sample data, seed 42. The split is 90 train, 30 validation and 30 test, stratified by topic, so each topic has 15 train, 5 validation and 5 test sentences.

| Model | 5-fold CV accuracy | Validation accuracy | Validation macro F1 |
| --- | --- | --- | --- |
| Logistic regression (C=1.0) | 0.422 | 0.600 | 0.615 |
| PyTorch neural net | not run | 0.300 | 0.243 |
| Always guess the most common topic | not run | not run | test accuracy 0.167 |

The winner on validation macro F1 was logistic regression. Refit on train plus validation, it scored **0.667 accuracy and 0.665 macro F1 on the held out test set of 30 sentences**.

Per topic on the test set:

| Topic | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Construction | 0.500 | 0.400 | 0.444 |
| Education | 0.600 | 0.600 | 0.600 |
| Food | 0.667 | 0.800 | 0.727 |
| Health | 0.667 | 0.800 | 0.727 |
| Sports | 1.000 | 0.800 | 0.889 |
| Technology | 0.600 | 0.600 | 0.600 |

Read the test score with care. Thirty sentences is a tiny test set, so two or three sentences either way move the score a lot. The 5-fold cross validated accuracy of 0.422 on the training set is the number I trust most, and it is much lower than the test score. The model is right about half the time on unseen sentences, which beats guessing (0.167) by a clear margin but is nowhere near good enough to trust blindly.

The mistakes are instructive, not random. The model confuses topics that share words: "வேலை" shows up in construction sentences and in others, "பால்" sits in both food and health, and "செயற்கை நுண்ணறிவு" appears in an education sentence and a technology sentence in my own data, so the label itself is ambiguous there. Short sentences with one shared word and nothing else give it almost nothing to work with, and its confidence drops to around 0.2 on those. That is the model telling the truth about what it does not know.

The neural net result is part of the lesson, same as in my BOQ rate predictor. A net with thousands of weights and 90 training rows memorises instead of learning, and it scored half the baseline on validation. On a bigger dataset it might earn its place. On 150 sentences it does not, and the repo says so plainly.

## Sample data

The file `data/tamil_texts.csv` holds 150 sentences I wrote myself, 25 per topic, in everyday Tamil. They cover ordinary things: a wall being built, a maths lesson, idli and sambar, a morning walk, a cricket match, a new phone. They are sample sentences, not text from a real corpus or a real client. Treat them as practice data.

## How to run it

You need Python 3.10 or newer.

Install the dependencies. PyTorch comes from the CPU index so the download stays small and does not pull in CUDA libraries:

```bash
pip install -r requirements.txt
```

Train both models, compare them, and save the best:

```bash
python -m tamil_text_classifier train data/tamil_texts.csv
```

Predict the topic of a Tamil sentence:

```bash
python -m tamil_text_classifier predict --text "கிரிக்கெட் போட்டியில் இந்திய அணி வெற்றி பெற்றது."
```

You can pass more than one sentence. Each line shows the predicted topic and a confidence between 0 and 1.

Options for training: `--seed` sets the random seed (default 42), and `--output-dir` sets where the model and results go (default `models/`). Options for prediction: `--model-dir` points at a directory holding a trained model (default `models/`).

Run the tests:

```bash
python -m pytest tests/ -v
```

## How it works

The data is split before anything is trained: 60 percent train, 20 percent validation, 20 percent test, stratified by topic so every topic appears in each set. The split happens first so no model ever sees the test sentences while it is being built or picked.

The baseline turns each sentence into TF-IDF weights over word unigrams and bigrams, then fits a logistic regression. Its C value is picked by 5-fold cross-validation on the training set alone.

The neural net builds a vocabulary from the training sentences only, turns each sentence into the mean of its word embeddings, then one hidden layer and a linear head. It trains with Adam and early stopping on the validation set.

Model selection follows the order a real project follows. Each model is scored on the validation set, and the highest validation macro F1 wins. The winner is refit on train plus validation, so the saved model has seen everything except the test sentences, and the test set is scored once at the end. For the neural net, the refit runs for the same number of epochs the best model reached, without early stopping, so the test set is never used to decide when to stop.

## Honest scope

This is a learning project, not a production classifier. It works best on sentences that look like the ones in its sample file, and it will be wrong on anything unusual. The sample data is small and written by one person, so the sentences share my habits and my vocabulary. If you train it on a bigger, more varied Tamil corpus, it will do better, but you should still check its answers before they go anywhere near a real user.

The obvious next steps are more data, and better features for Tamil: character n-grams to catch word endings, and a proper Tamil stemmer instead of treating every inflected form as a different word. Both are on my list for a later version.

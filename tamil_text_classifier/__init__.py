"""Tamil text classifier: topic classification for Tamil sentences.

Two models are compared on the same splits: a TF-IDF plus logistic
regression baseline, and a small PyTorch neural net. The baseline is
expected to win on a dataset this small, and the code says so.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"

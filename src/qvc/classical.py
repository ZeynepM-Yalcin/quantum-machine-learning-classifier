"""Classical baselines with scikit-learn's default settings."""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def classical_models(seed=0):
    return {
        "Logistic regression": LogisticRegression(),
        "SVM (RBF kernel)": SVC(),
    }

"""Classical baselines with scikit-learn's default settings, plus one tuned SVM."""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def classical_models(seed=0):
    return {
        "Logistic regression": LogisticRegression(),
        "SVM (RBF kernel)": SVC(),
        # Settings picked by 5-fold cross-validation on the training data only.
        "SVM, tuned": GridSearchCV(
            SVC(), {"C": [0.1, 1, 10, 100], "gamma": [0.1, 0.3, 1, 3, 10]}, cv=5
        ),
        # 5 hidden units give 21 parameters, the same as the 3-layer quantum circuit.
        "Small neural network": MLPClassifier((5,), solver="lbfgs", max_iter=2000, random_state=seed),
    }

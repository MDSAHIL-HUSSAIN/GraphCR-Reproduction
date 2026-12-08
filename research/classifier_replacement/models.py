"""Common binary estimator interface for original GraphCR and frozen V1."""
import numpy as np


class BinaryModel:
    classes_ = np.array([0, 1])

    def __init__(self, kind, estimator, width):
        self.kind = kind
        self.estimator = estimator
        self.width = width
        self.columns = [list(estimator.classes_).index(label) for label in self.classes_]

    def predict_proba(self, rows):
        rows = checked_matrix(rows)
        if rows.shape[1] != self.width:
            raise ValueError("Feature column count changed")
        if self.kind == "catboost":
            scores = self.estimator.predict_proba(rows, thread_count=1)
        elif self.kind == "lightgbm":
            positive = self.estimator.booster_.predict(rows, num_threads=1)
            scores = np.column_stack((1.0-positive, positive))
        else:
            scores = self.estimator.predict_proba(rows)
        scores = np.asarray(scores)[:, self.columns]
        if (scores.shape != (len(rows), 2) or not np.isfinite(scores).all()
                or (scores < 0).any() or (scores > 1).any()
                or not np.allclose(scores.sum(axis=1), 1)):
            raise ValueError("Invalid binary match probabilities")
        return scores

    def predict(self, rows):
        return self.classes_[np.argmax(self.predict_proba(rows), axis=1)]


def checked_matrix(rows):
    rows = np.asarray(rows)
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError("The original GraphCR feature matrix must be finite and rectangular")
    return rows


def fit_model(kind, settings, seed, rows, labels):
    rows = checked_matrix(rows)
    if set(labels) != {0, 1}:
        raise ValueError("Original final training sample must have both classes")
    if kind == "catboost":
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier(**settings, random_seed=seed, thread_count=1,
                                       allow_writing_files=False, verbose=False)
    elif kind == "lightgbm":
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(**settings, random_state=seed, n_jobs=1,
                                   deterministic=True, force_col_wise=True, verbosity=-1)
    elif kind == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        estimator = ExtraTreesClassifier(**settings, random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"Unknown classifier: {kind}")
    estimator.fit(rows, labels)
    return BinaryModel(kind, estimator, rows.shape[1])


class GraphPredictions:
    """Serve predictions in GraphCR's exact verified edge order."""
    classes_ = BinaryModel.classes_

    def __init__(self, model, features):
        self.features = checked_matrix(features)
        self.scores = np.vstack([model.predict_proba(self.features[i:i+16384])
                                 for i in range(0,len(self.features),16384)])
        self.cursor = 0
        self.end = 0

    def checked_span(self, rows):
        stop = self.cursor + len(rows)
        if stop > len(self.features) or not np.array_equal(rows,self.features[self.cursor:stop]):
            raise ValueError("GraphCR prediction feature order changed")
        return stop

    def predict(self, rows):
        if self.cursor != self.end:
            raise ValueError("GraphCR did not consume probabilities for the previous component")
        self.end = self.checked_span(rows)
        return self.classes_[np.argmax(self.scores[self.cursor:self.end],axis=1)]

    def predict_proba(self, rows):
        stop = self.checked_span(rows)
        if stop > self.end:
            raise ValueError("V1 requested probabilities outside the current component")
        scores = self.scores[self.cursor:stop]
        self.cursor = stop
        return scores

    def verify_complete(self):
        if self.cursor != len(self.features):
            raise ValueError("GraphCR did not use all retained-edge predictions")

"""Custom estimators used by model.py.

They live in their own module so a model saved with joblib (models/rent_model.joblib) can be
loaded from any script: `sys.path.insert(0, "code"); import rent_models` before joblib.load.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone


class MedianBaseline(BaseEstimator, RegressorMixin):
    """Median training rent for the same bedroom count and property type."""
    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.t2_ = s.groupby([X.beds, X.property_type]).median()
        self.t1_ = s.groupby(X.beds).median(); self.all_ = s.median()
        return self

    def predict(self, X):
        keys = list(zip(X.beds, X.property_type))
        out = [self.t2_.get(k, self.t1_.get(k[0], self.all_)) for k in keys]
        return np.asarray(out, float)


class MeanEnsemble(BaseEstimator, RegressorMixin):
    """Average of the members' predictions in dollars. Members keep their own settings."""
    def __init__(self, models=None):
        self.models = models

    def fit(self, X, y):
        self.models_ = [clone(m).fit(X, y) for m in self.models]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)

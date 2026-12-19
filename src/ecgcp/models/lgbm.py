"""One-vs-rest LightGBM with early stopping on an inner dev fold, then refit."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np


class OVRLightGBM:
    def __init__(self, params: dict, max_rounds: int = 3000, early_stopping_rounds: int = 100,
                 eval_metric: str = "binary_logloss", seed: int = 42):
        self.params = dict(params, metric=eval_metric, seed=seed, bagging_seed=seed,
                           feature_fraction_seed=seed, data_random_seed=seed)
        self.max_rounds = max_rounds
        self.es_rounds = early_stopping_rounds
        self.boosters: list[lgb.Booster] = []
        self.best_iters: list[int] = []

    def fit(self, X_tr, Y_tr, X_dev, Y_dev, X_refit=None, Y_refit=None, feature_names=None):
        """Early-stop each class on (X_dev, Y_dev); optionally refit on (X_refit, Y_refit)."""
        self.boosters, self.best_iters = [], []
        for k in range(Y_tr.shape[1]):
            dtr = lgb.Dataset(X_tr, Y_tr[:, k], feature_name=feature_names, free_raw_data=False)
            ddev = lgb.Dataset(X_dev, Y_dev[:, k], reference=dtr)
            b = lgb.train(self.params, dtr, num_boost_round=self.max_rounds, valid_sets=[ddev],
                          callbacks=[lgb.early_stopping(self.es_rounds, verbose=False)])
            best = b.best_iteration
            self.best_iters.append(best)
            if X_refit is not None:
                dall = lgb.Dataset(X_refit, Y_refit[:, k], feature_name=feature_names)
                b = lgb.train(self.params, dall, num_boost_round=best)
            self.boosters.append(b)
        return self

    def predict_logits(self, X) -> np.ndarray:
        """Raw margins (log-odds); needed later for temperature scaling."""
        return np.column_stack([b.predict(X, raw_score=True) for b in self.boosters])

    def predict_proba(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.predict_logits(X)))

    def feature_importance(self, kind: str = "gain") -> np.ndarray:
        return np.column_stack([b.feature_importance(kind) for b in self.boosters])

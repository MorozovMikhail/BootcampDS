from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CATEGORICAL, GROUP

PCTR_REGIME_START_DAY = 3


@dataclass(frozen=True)
class ModelConfig:
    learning_rate: float = 0.05
    max_iter: int = 400
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 200
    l2_regularization: float = 1.0
    recent_regime_weight: float = 3.0
    random_state: int = 0


def training_mask(frame: pd.DataFrame) -> np.ndarray:
    return frame.groupby(GROUP)["target"].transform("max").gt(0).to_numpy()


def sample_weights(frame: pd.DataFrame, config: ModelConfig) -> np.ndarray:
    recent = frame["day"].to_numpy() >= PCTR_REGIME_START_DAY
    return np.where(recent, config.recent_regime_weight, 1.0)


def fit_model(features: pd.DataFrame, frame: pd.DataFrame, config: ModelConfig = ModelConfig()):
    rows = training_mask(frame)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        categorical_features=[column in CATEGORICAL for column in features.columns],
        early_stopping=False,
        random_state=config.random_state,
    )
    return model.fit(features[rows], frame["target"][rows], sample_weight=sample_weights(frame[rows], config))

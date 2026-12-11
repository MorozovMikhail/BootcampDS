import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ranking.features import GROUP, build_features
from ranking.metric import ndcg_per_search
from ranking.model import PCTR_REGIME_START_DAY, ModelConfig, fit_model, training_mask

TEXT_COLUMNS = {"search_id": "string", "item_id": "string", "query": "string", "title": "string"}


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=TEXT_COLUMNS)


def validate(train: pd.DataFrame, features: pd.DataFrame, config: ModelConfig, n_folds: int = 4) -> None:
    recent = np.flatnonzero((train["day"].to_numpy() >= PCTR_REGIME_START_DAY) & training_mask(train))
    folds = GroupKFold(n_folds).split(recent, groups=train[GROUP].to_numpy()[recent])
    model_scores, pctr_scores = [], []
    for fold, (_, holdout) in enumerate(folds, start=1):
        held = np.zeros(len(train), dtype=bool)
        held[recent[holdout]] = True
        model = fit_model(features[~held], train[~held], config)
        evaluated = train[held].assign(score=model.predict(features[held]))
        model_scores.append(ndcg_per_search(evaluated))
        pctr_scores.append(ndcg_per_search(evaluated, score="pctr"))
        print(f"fold {fold}: NDCG@10 = {model_scores[-1].mean():.5f} (pctr {pctr_scores[-1].mean():.5f})")
    model_ndcg, pctr_ndcg = pd.concat(model_scores), pd.concat(pctr_scores)
    stderr = model_ndcg.std() / np.sqrt(len(model_ndcg))
    print(f"validation: NDCG@10 = {model_ndcg.mean():.5f} ± {stderr:.5f}, "
          f"pctr = {pctr_ndcg.mean():.5f}, searches = {len(model_ndcg)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="папка с train.csv.gz и test.csv.gz")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--validate", action="store_true", help="сначала оценить качество на валидации")
    args = parser.parse_args()
    config = ModelConfig()

    train = load(args.data / "train.csv.gz")
    train_features = build_features(train)
    if args.validate:
        validate(train, train_features, config)

    model = fit_model(train_features, train, config)
    del train_features

    test = load(args.data / "test.csv.gz")
    submission = test[["search_id", "item_id"]].assign(score=model.predict(build_features(test)))
    submission.to_csv(args.output, index=False)
    print(f"{args.output}: {len(submission):,} строк")


if __name__ == "__main__":
    main()

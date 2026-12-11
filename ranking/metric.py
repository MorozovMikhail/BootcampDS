import numpy as np
import pandas as pd

CUTOFF = 10


def ndcg_at_k(frame: pd.DataFrame, score: str = "score", k: int = CUTOFF) -> float:
    return float(ndcg_per_search(frame, score, k).mean())


def ndcg_per_search(frame: pd.DataFrame, score: str = "score", k: int = CUTOFF) -> pd.Series:
    data = frame[["search_id", "item_id", score, "target"]]
    data = data[data.groupby("search_id")["target"].transform("max") > 0]

    ranked = data.sort_values(["search_id", score, "item_id"], ascending=[True, False, True])
    dcg = _top_k_dcg(ranked, k)
    ideal = _top_k_dcg(data.sort_values(["search_id", "target"], ascending=[True, False]), k)
    return dcg / ideal


def _top_k_dcg(ranked: pd.DataFrame, k: int) -> pd.Series:
    position = ranked.groupby("search_id", sort=False).cumcount().to_numpy()
    gain = np.where(position < k, ranked["target"].to_numpy() / np.log2(position + 2.0), 0.0)
    return pd.Series(gain, index=ranked["search_id"].to_numpy()).groupby(level=0, sort=True).sum()

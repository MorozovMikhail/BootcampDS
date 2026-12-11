import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

GROUP = "search_id"
CATEGORICAL = ["category"]

HIDDEN_MARKER = "[скрыто]"
_TOKEN = re.compile(r"\w+")
_STEM_LENGTH = 4
_RELATIVE = ["log_price", "log_age", "query_coverage", "stem_coverage", "title_coverage",
             "char_similarity", "logcat_share", "logcat_hours_gap"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    groups = frame[GROUP]
    base = pd.concat([_item_features(frame), _history_features(frame, groups),
                      _text_features(frame), _search_context(frame, groups)], axis=1)
    return pd.concat([base, _pctr_features(frame["pctr"], groups), _within_search(base[_RELATIVE], groups)],
                     axis=1).astype(np.float32)


def _item_features(frame):
    return pd.DataFrame({
        "log_price": np.log1p(frame["price"]),
        "zero_price": frame["price"].eq(0),
        "log_age": np.log1p(frame["item_age_days"]),
    })


def _pctr_features(pctr, groups):
    by_search = pctr.groupby(groups)
    return pd.DataFrame({
        "pctr_rank": by_search.rank(pct=True, ascending=False),
        "pctr_z": (pctr - by_search.transform("mean")) / by_search.transform("std").replace(0, np.nan),
        "pctr_log_ratio": np.log((pctr + 1e-4) / (by_search.transform("max") + 1e-4)),
    })


def _history_features(frame, groups):
    hours = frame["user_logcat_hours_since_view"]
    logcat_views = frame["user_logcat_views_7d"]
    price_gap = frame["price_vs_user_logcat_median_7d"]
    return pd.DataFrame({
        "seen_item": frame["user_item_views_7d"].gt(0),
        "logcat_share": frame["user_logcat_view_share_7d"],
        "logcat_hours_gap": hours - hours.groupby(groups).transform("min"),
        "logcat_views_vs_max": logcat_views / logcat_views.groupby(groups).transform("max").replace(0, np.nan),
        "price_vs_logcat_median": price_gap,
        "abs_price_vs_logcat_median": price_gap.abs(),
    })


def _text_features(frame, chunk_size=250_000):
    return pd.concat([_text_chunk(frame.iloc[start:start + chunk_size])
                      for start in range(0, len(frame), chunk_size)])


def _text_chunk(frame):
    query = frame["query"].fillna("").map(_normalize)
    title = frame["title"].fillna("").map(_normalize)
    query_tokens, title_tokens = query.map(_tokens), title.map(_tokens)
    query_stems, title_stems = query_tokens.map(_stems), title_tokens.map(_stems)
    return pd.DataFrame({
        "query_coverage": _coverage(query_tokens, title_tokens),
        "stem_coverage": _coverage(query_stems, title_stems),
        "title_coverage": _coverage(title_stems, query_stems),
        "number_coverage": _coverage(query_tokens.map(_numbers), title_tokens.map(_numbers)),
        "char_similarity": _char_cosine(query, title),
        "query_tokens": query_tokens.map(len),
        "title_tokens": title_tokens.map(len),
        "hidden_contact": frame["title"].str.contains(HIDDEN_MARKER, regex=False, na=False),
    })


def _search_context(frame, groups):
    title = frame["title"].fillna("").str.lower()
    return pd.DataFrame({
        "category": frame["category"],
        "search_size": groups.groupby(groups).transform("size"),
        "user_history_present": frame["user_history_present"],
        "title_duplicates": title.groupby([groups, title]).transform("size"),
    })


def _within_search(features, groups):
    by_search = features.groupby(groups)
    ranks = by_search.rank(pct=True, ascending=False).add_suffix("_rank")
    deltas = (features - by_search.transform("median")).add_suffix("_delta")
    return pd.concat([ranks, deltas], axis=1)


def _normalize(text):
    return text.lower().replace("ё", "е")


def _tokens(text):
    return frozenset(_TOKEN.findall(text))


def _stems(tokens):
    return frozenset(token[:_STEM_LENGTH] for token in tokens)


def _numbers(tokens):
    return frozenset(token for token in tokens if token.isdigit())


def _coverage(source, target):
    return pd.Series([len(s & t) / len(s) if s else np.nan for s, t in zip(source, target)],
                     index=source.index, dtype=float)


def _char_cosine(query, title):
    vectorizer = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 3), n_features=2**20,
                                   alternate_sign=False, norm="l2")
    unique_queries, query_index = np.unique(query.to_numpy(dtype=str), return_inverse=True)
    query_vectors = vectorizer.transform(unique_queries)[query_index]
    title_vectors = vectorizer.transform(title.to_numpy(dtype=str))
    return pd.Series(np.asarray(query_vectors.multiply(title_vectors).sum(axis=1)).ravel(), index=query.index)

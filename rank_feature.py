import argparse
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from utils import ITEM_COL, LABEL_COL, USER_COL


DEFAULT_DATA_DIR = "user_data"
DEFAULT_MODE = "offline"
DEFAULT_ARTICLE_PATH = "../data/articles.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build lightweight rank features for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--article-path", default=DEFAULT_ARTICLE_PATH)
    return parser.parse_args()


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_data(args: argparse.Namespace):
    mode_dir = Path(args.data_dir) / args.mode
    recall_df = pd.read_pickle(mode_dir / "recall_merged.pkl")
    query_df = pd.read_pickle(mode_dir / "query.pkl")
    click_df = pd.read_pickle(mode_dir / "click.pkl")
    article_df = pd.read_csv(args.article_path)
    w2v_item_emb = load_pickle(mode_dir / "w2v_item_emb.pkl")
    itemcf_i2i_sim = load_pickle(mode_dir / "itemcf_i2i_sim.pkl")
    binetwork_i2i_sim = load_pickle(mode_dir / "binetwork_i2i_sim.pkl")
    return mode_dir, recall_df, query_df, click_df, article_df, w2v_item_emb, itemcf_i2i_sim, binetwork_i2i_sim


def filter_recall_users(recall_df: pd.DataFrame, query_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    # 线下模式只保留有真实标签的验证用户，线上模式保留全部 query 用户。
    if mode == "offline":
        valid_users = query_df.loc[query_df[ITEM_COL] != -1, USER_COL].drop_duplicates()
    else:
        valid_users = query_df[USER_COL].drop_duplicates()

    return recall_df[recall_df[USER_COL].isin(valid_users)].copy()


def build_user_stats(click_df: pd.DataFrame) -> pd.DataFrame:
    user_stats = (
        click_df.groupby(USER_COL)
        .agg(
            user_click_count=(ITEM_COL, "size"),
            user_unique_item_count=(ITEM_COL, "nunique"),
        )
        .reset_index()
    )
    return user_stats


def build_item_stats(click_df: pd.DataFrame) -> pd.DataFrame:
    item_stats = (
        click_df.groupby(ITEM_COL)
        .agg(
            item_click_count=(USER_COL, "size"),
            item_user_count=(USER_COL, "nunique"),
        )
        .reset_index()
    )
    return item_stats


def build_user_last_click(click_df: pd.DataFrame) -> pd.DataFrame:
    last_click = (
        click_df.sort_values([USER_COL, "click_timestamp"])
        .groupby(USER_COL, as_index=False)
        .tail(1)
        [[USER_COL, ITEM_COL]]
        .rename(columns={ITEM_COL: "user_last_item"})
    )
    return last_click


def build_user_recent_clicks(click_df: pd.DataFrame, recent_n: int = 3) -> pd.DataFrame:
    recent_clicks = (
        click_df.sort_values([USER_COL, "click_timestamp"])
        .groupby(USER_COL)[ITEM_COL]
        .apply(lambda x: x.tail(recent_n).tolist())
        .reset_index()
        .rename(columns={ITEM_COL: "user_recent_items"})
    )
    return recent_clicks


def build_article_features(article_df: pd.DataFrame) -> pd.DataFrame:
    article_features = article_df.rename(
        columns={
            "article_id": ITEM_COL,
            "category_id": "candidate_category_id",
            "created_at_ts": "candidate_created_at_ts",
            "words_count": "candidate_words_count",
        }
    )
    return article_features


def build_last_item_article_info(article_df: pd.DataFrame) -> pd.DataFrame:
    last_item_article = article_df.rename(
        columns={
            "article_id": "user_last_item",
            "category_id": "last_category_id",
            "created_at_ts": "last_created_at_ts",
            "words_count": "last_words_count",
        }
    )
    return last_item_article


def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def build_sim_last_1(feature_df: pd.DataFrame, w2v_item_emb: Dict[int, np.ndarray]) -> pd.DataFrame:
    sim_list: List[float] = []
    for candidate_item, last_item in zip(feature_df[ITEM_COL], feature_df["user_last_item"]):
        candidate_vec = w2v_item_emb.get(candidate_item)
        last_vec = w2v_item_emb.get(last_item)

        if candidate_vec is None or last_vec is None:
            sim_list.append(0.0)
        else:
            sim_list.append(cosine_sim(candidate_vec, last_vec))

    feature_df["sim_last_1"] = np.array(sim_list, dtype=np.float32)
    return feature_df


def build_i2i_last_item_sim_df(
    feature_df: pd.DataFrame,
    i2i_sim: Dict[int, List],
    feature_name: str,
) -> pd.DataFrame:
    # 只展开当前特征表中实际出现过的 user_last_item，避免把整个 i2i 相似矩阵都转成明细表。
    last_items = feature_df["user_last_item"].dropna().astype("int64").unique().tolist()
    rows = []

    for last_item in last_items:
        for sim_item_id, sim_score in i2i_sim.get(int(last_item), []):
            rows.append(
                {
                    "user_last_item": int(last_item),
                    ITEM_COL: int(sim_item_id),
                    feature_name: np.float32(sim_score),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["user_last_item", ITEM_COL, feature_name])

    return pd.DataFrame(rows)


def build_recent_i2i_sim_features(
    feature_df: pd.DataFrame,
    i2i_sim: Dict[int, List],
    feature_prefix: str,
) -> pd.DataFrame:
    # 只把当前会用到的源 item 相似邻居转成 dict，方便后面做最近 3 个点击的快速查表。
    recent_items = feature_df["user_recent_items"].dropna().tolist()
    source_items = {
        int(item_id)
        for item_list in recent_items
        for item_id in item_list
    }
    sim_lookup = {
        item_id: {int(sim_item_id): float(sim_score) for sim_item_id, sim_score in i2i_sim.get(item_id, [])}
        for item_id in source_items
    }

    max_scores: List[float] = []
    mean_scores: List[float] = []

    for candidate_item, item_list in zip(feature_df[ITEM_COL], feature_df["user_recent_items"]):
        if not item_list:
            max_scores.append(0.0)
            mean_scores.append(0.0)
            continue

        sim_scores = [sim_lookup.get(int(item_id), {}).get(int(candidate_item), 0.0) for item_id in item_list]
        max_scores.append(max(sim_scores))
        mean_scores.append(float(sum(sim_scores) / len(sim_scores)))

    feature_df[f"{feature_prefix}_sim_last_3_max"] = np.array(max_scores, dtype=np.float32)
    feature_df[f"{feature_prefix}_sim_last_3_mean"] = np.array(mean_scores, dtype=np.float32)
    return feature_df


def build_rank_features(
    recall_df: pd.DataFrame,
    click_df: pd.DataFrame,
    article_df: pd.DataFrame,
    w2v_item_emb: Dict[int, np.ndarray],
    itemcf_i2i_sim: Dict[int, List],
    binetwork_i2i_sim: Dict[int, List],
) -> pd.DataFrame:
    user_stats = build_user_stats(click_df)
    item_stats = build_item_stats(click_df)
    user_last_click = build_user_last_click(click_df)
    user_recent_clicks = build_user_recent_clicks(click_df, recent_n=3)
    article_features = build_article_features(article_df)
    last_item_article = build_last_item_article_info(article_df)

    feature_df = recall_df.copy()
    feature_df["recall_cnt"] = (
        (feature_df["itemcf_score"] > 0).astype("int8")
        + (feature_df["binetwork_score"] > 0).astype("int8")
        + (feature_df["w2v_score"] > 0).astype("int8")
        + (feature_df["youtubeDNN_score"] > 0).astype("int8")
    )

    feature_df = feature_df.merge(user_stats, on=USER_COL, how="left")
    feature_df = feature_df.merge(item_stats, on=ITEM_COL, how="left")
    feature_df = feature_df.merge(user_last_click, on=USER_COL, how="left")
    feature_df = feature_df.merge(user_recent_clicks, on=USER_COL, how="left")
    feature_df = feature_df.merge(article_features, on=ITEM_COL, how="left")
    feature_df = feature_df.merge(last_item_article, on="user_last_item", how="left")

    # 用保存下来的 itemcf / binetwork 相似度矩阵，补充“候选和最后点击文章”的显式共现相似度。
    itemcf_last_item_sim = build_i2i_last_item_sim_df(
        feature_df=feature_df,
        i2i_sim=itemcf_i2i_sim,
        feature_name="itemcf_sim_last_1",
    )
    binetwork_last_item_sim = build_i2i_last_item_sim_df(
        feature_df=feature_df,
        i2i_sim=binetwork_i2i_sim,
        feature_name="binetwork_sim_last_1",
    )
    feature_df = feature_df.merge(itemcf_last_item_sim, on=["user_last_item", ITEM_COL], how="left")
    feature_df = feature_df.merge(binetwork_last_item_sim, on=["user_last_item", ITEM_COL], how="left")

    feature_df["candidate_is_same_cat_as_last"] = (
        feature_df["candidate_category_id"] == feature_df["last_category_id"]
    ).astype("int8")
    feature_df["candidate_words_count_diff_last"] = (
        feature_df["candidate_words_count"] - feature_df["last_words_count"]
    ).fillna(0).astype("float32")
    feature_df["candidate_created_at_diff_last"] = (
        feature_df["candidate_created_at_ts"] - feature_df["last_created_at_ts"]
    ).fillna(0).astype("float32")

    feature_df = build_sim_last_1(feature_df=feature_df, w2v_item_emb=w2v_item_emb)
    feature_df = build_recent_i2i_sim_features(
        feature_df=feature_df,
        i2i_sim=itemcf_i2i_sim,
        feature_prefix="itemcf",
    )
    feature_df = build_recent_i2i_sim_features(
        feature_df=feature_df,
        i2i_sim=binetwork_i2i_sim,
        feature_prefix="binetwork",
    )
    feature_df["itemcf_sim_last_1"] = feature_df["itemcf_sim_last_1"].fillna(0).astype("float32")
    feature_df["binetwork_sim_last_1"] = feature_df["binetwork_sim_last_1"].fillna(0).astype("float32")

    feature_df["user_click_count"] = feature_df["user_click_count"].fillna(0).astype("int32")
    feature_df["user_unique_item_count"] = feature_df["user_unique_item_count"].fillna(0).astype("int32")
    feature_df["item_click_count"] = feature_df["item_click_count"].fillna(0).astype("int32")
    feature_df["item_user_count"] = feature_df["item_user_count"].fillna(0).astype("int32")
    feature_df["candidate_category_id"] = feature_df["candidate_category_id"].fillna(-1).astype("int32")
    feature_df["candidate_created_at_ts"] = feature_df["candidate_created_at_ts"].fillna(0).astype("int64")
    feature_df["candidate_words_count"] = feature_df["candidate_words_count"].fillna(0).astype("int32")

    return feature_df[
        [
            USER_COL,
            ITEM_COL,
            LABEL_COL,
            "itemcf_score",
            "binetwork_score",
            "w2v_score",
            "youtubeDNN_score",
            "merge_score",
            "rank",
            "recall_cnt",
            "user_click_count",
            "user_unique_item_count",
            "item_click_count",
            "item_user_count",
            "candidate_category_id",
            "candidate_created_at_ts",
            "candidate_words_count",
            "candidate_is_same_cat_as_last",
            "candidate_words_count_diff_last",
            "candidate_created_at_diff_last",
            "sim_last_1",
            "itemcf_sim_last_1",
            "binetwork_sim_last_1",
            "itemcf_sim_last_3_max",
            "itemcf_sim_last_3_mean",
            "binetwork_sim_last_3_max",
            "binetwork_sim_last_3_mean",
        ]
    ].copy()


def save_feature_df(feature_df: pd.DataFrame, mode_dir: Path) -> None:
    feature_df.to_pickle(mode_dir / "rank_feature.pkl")


def main() -> None:
    args = parse_args()
    (
        mode_dir,
        recall_df,
        query_df,
        click_df,
        article_df,
        w2v_item_emb,
        itemcf_i2i_sim,
        binetwork_i2i_sim,
    ) = load_data(args)

    recall_df = filter_recall_users(recall_df=recall_df, query_df=query_df, mode=args.mode)
    feature_df = build_rank_features(
        recall_df=recall_df,
        click_df=click_df,
        article_df=article_df,
        w2v_item_emb=w2v_item_emb,
        itemcf_i2i_sim=itemcf_i2i_sim,
        binetwork_i2i_sim=binetwork_i2i_sim,
    )
    save_feature_df(feature_df=feature_df, mode_dir=mode_dir)

    print(f"mode: {args.mode}")
    print(f"rank feature shape: {feature_df.shape}")
    print(f"user num: {feature_df[USER_COL].nunique()}")
    print(f"saved to: {mode_dir / 'rank_feature.pkl'}")


if __name__ == "__main__":
    main()

from typing import Dict, Sequence

import pandas as pd


USER_COL = "user_id"
ITEM_COL = "click_article_id"
SCORE_COL = "pred_score"
RANK_COL = "rank"
LABEL_COL = "label"
UNKNOWN_ITEM_ID = -1


def add_recall_label(recall_df: pd.DataFrame, query_df: pd.DataFrame) -> pd.DataFrame:
    """给召回结果添加 label，线下验证用户为 0/1，测试用户为空。"""
    label_df = query_df[[USER_COL, ITEM_COL]].rename(columns={ITEM_COL: "target_item_id"})
    recall_df = recall_df.merge(label_df, on=USER_COL, how="left")

    has_label = recall_df["target_item_id"].notna() & (recall_df["target_item_id"] != UNKNOWN_ITEM_ID)
    recall_df[LABEL_COL] = pd.NA
    recall_df.loc[has_label, LABEL_COL] = (
        recall_df.loc[has_label, ITEM_COL] == recall_df.loc[has_label, "target_item_id"]
    ).astype(int)

    return recall_df.drop(columns=["target_item_id"])


def evaluate_recall(
    recall_df: pd.DataFrame,
    query_df: pd.DataFrame,
    topks: Sequence[int] = (5, 10, 20, 100),
) -> Dict[str, float]:
    """计算有真实标签用户的多组 HR@K 和 MRR@K。"""
    topks = sorted(set(topks))
    valid_query = query_df[query_df[ITEM_COL] != UNKNOWN_ITEM_ID][[USER_COL, ITEM_COL]].copy()
    metrics = {"eval_user_num": valid_query[USER_COL].nunique()}

    if valid_query.empty:
        for topk in topks:
            metrics[f"hr@{topk}"] = 0.0
            metrics[f"mrr@{topk}"] = 0.0
        return metrics

    max_topk = max(topks)
    eval_df = recall_df[recall_df[RANK_COL] <= max_topk][[USER_COL, ITEM_COL, RANK_COL]].copy()
    eval_df = eval_df.merge(
        valid_query.rename(columns={ITEM_COL: "target_item_id"}),
        on=USER_COL,
        how="inner",
    )
    hit_df = eval_df[eval_df[ITEM_COL] == eval_df["target_item_id"]].copy()

    if hit_df.empty:
        for topk in topks:
            metrics[f"hr@{topk}"] = 0.0
            metrics[f"mrr@{topk}"] = 0.0
        return metrics

    first_hit = hit_df.sort_values([USER_COL, RANK_COL]).drop_duplicates(USER_COL)

    for topk in topks:
        topk_hit = first_hit[first_hit[RANK_COL] <= topk]
        metrics[f"hr@{topk}"] = len(topk_hit) / metrics["eval_user_num"]
        metrics[f"mrr@{topk}"] = (1.0 / topk_hit[RANK_COL]).sum() / metrics["eval_user_num"]

    return metrics

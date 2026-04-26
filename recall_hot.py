import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from tqdm import tqdm

from utils import (
    ITEM_COL,
    RANK_COL,
    SCORE_COL,
    USER_COL,
    add_recall_label,
    evaluate_recall,
)


DEFAULT_DATA_DIR = "user_data"
DEFAULT_MODE = "offline"
DEFAULT_ARTICLE_PATH = "../data/articles.csv"
DEFAULT_RECALL_ITEM_NUM = 50
DEFAULT_EVAL_TOPKS = "5,10,20,50"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hot recall for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--article-path", default=DEFAULT_ARTICLE_PATH)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    return parser.parse_args()


def load_data(data_dir: str, mode: str, article_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    mode_dir = Path(data_dir) / mode
    click = pd.read_pickle(mode_dir / "click.pkl")
    query = pd.read_pickle(mode_dir / "query.pkl")
    article = pd.read_csv(article_path)
    return click, query, article, mode_dir


def build_user_item_history(click: pd.DataFrame) -> Dict[int, List[int]]:
    # click 已经在 data.py 中按 user_id、click_timestamp 排序，这里直接按顺序聚合。
    return click.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()


def build_article_category_map(article_df: pd.DataFrame) -> Dict[int, int]:
    return article_df.set_index("article_id")["category_id"].to_dict()


def build_global_hot_items(click: pd.DataFrame) -> List[Tuple[int, float]]:
    # 用点击次数构造全局热门榜，分数先用 log1p(click_count)。
    hot_df = (
        click.groupby(ITEM_COL)
        .size()
        .reset_index(name="click_count")
        .sort_values(["click_count", ITEM_COL], ascending=[False, True])
        .reset_index(drop=True)
    )
    hot_df[SCORE_COL] = hot_df["click_count"].map(lambda x: float(math.log1p(x)))
    return list(hot_df[[ITEM_COL, SCORE_COL]].itertuples(index=False, name=None))


def build_category_hot_items(click: pd.DataFrame, article_df: pd.DataFrame) -> Dict[int, List[Tuple[int, float]]]:
    article_category = article_df[["article_id", "category_id"]].rename(columns={"article_id": ITEM_COL})
    click_with_category = click[[ITEM_COL]].merge(article_category, on=ITEM_COL, how="left")
    click_with_category = click_with_category.dropna(subset=["category_id"]).copy()
    click_with_category["category_id"] = click_with_category["category_id"].astype("int32")

    hot_df = (
        click_with_category.groupby(["category_id", ITEM_COL])
        .size()
        .reset_index(name="click_count")
        .sort_values(["category_id", "click_count", ITEM_COL], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    hot_df[SCORE_COL] = hot_df["click_count"].map(lambda x: float(math.log1p(x)))

    category_hot = {}
    for category_id, group_df in hot_df.groupby("category_id"):
        category_hot[int(category_id)] = list(group_df[[ITEM_COL, SCORE_COL]].itertuples(index=False, name=None))

    return category_hot


def recall_one_user(
    item_list: List[int],
    article_category_map: Dict[int, int],
    category_hot_items: Dict[int, List[Tuple[int, float]]],
    global_hot_items: List[Tuple[int, float]],
    recall_item_num: int,
) -> List[Tuple[int, float]]:
    clicked_items = set(item_list)
    recall_items: List[Tuple[int, float]] = []
    used_items = set()

    # 热门召回：
    # 1. 统计最近 3 次点击中每个类别出现了几次
    # 2. 每出现一次，就给这个类别分配 10 个热门名额
    # 3. 不够再用全局热门补齐
    if item_list:
        recent_items = item_list[-3:]
        category_quota: Dict[int, int] = {}
        category_order: List[int] = []

        # 按最近点击顺序分配名额，越新的类别越先取。
        for item_id in reversed(recent_items):
            category_id = article_category_map.get(item_id)
            if category_id is None:
                continue
            if category_id not in category_quota:
                category_quota[category_id] = 0
                category_order.append(category_id)
            category_quota[category_id] += 10

        for category_id in category_order:
            keep_num = category_quota[category_id]
            keep_cnt = 0
            for hot_item_id, score in category_hot_items.get(category_id, []):
                if hot_item_id in clicked_items or hot_item_id in used_items:
                    continue
                recall_items.append((hot_item_id, score))
                used_items.add(hot_item_id)
                keep_cnt += 1
                if len(recall_items) >= recall_item_num or keep_cnt >= keep_num:
                    break
            if len(recall_items) >= recall_item_num:
                return recall_items

    for item_id, score in global_hot_items:
        if item_id in clicked_items or item_id in used_items:
            continue
        recall_items.append((item_id, score))
        used_items.add(item_id)
        if len(recall_items) >= recall_item_num:
            break

    return recall_items


def build_recall_result(
    query: pd.DataFrame,
    user_item_history: Dict[int, List[int]],
    article_category_map: Dict[int, int],
    category_hot_items: Dict[int, List[Tuple[int, float]]],
    global_hot_items: List[Tuple[int, float]],
    recall_item_num: int,
) -> pd.DataFrame:
    rows = []
    query_users = query[USER_COL].drop_duplicates().tolist()

    for user_id in tqdm(query_users, desc="recalling hot"):
        item_list = user_item_history.get(user_id, [])
        recall_items = recall_one_user(
            item_list=item_list,
            article_category_map=article_category_map,
            category_hot_items=category_hot_items,
            global_hot_items=global_hot_items,
            recall_item_num=recall_item_num,
        )
        for rank, (item_id, score) in enumerate(recall_items, start=1):
            rows.append(
                {
                    USER_COL: user_id,
                    ITEM_COL: item_id,
                    SCORE_COL: score,
                    RANK_COL: rank,
                }
            )

    return pd.DataFrame(rows, columns=[USER_COL, ITEM_COL, SCORE_COL, RANK_COL])


def parse_topks(topks: str, recall_item_num: int) -> List[int]:
    eval_topks = []
    for topk in topks.split(","):
        topk = topk.strip()
        if not topk:
            continue
        eval_topks.append(int(topk))

    return sorted({topk for topk in eval_topks if 0 < topk <= recall_item_num})


def main() -> None:
    args = parse_args()

    click, query, article_df, mode_dir = load_data(
        data_dir=args.data_dir,
        mode=args.mode,
        article_path=args.article_path,
    )
    user_item_history = build_user_item_history(click)
    article_category_map = build_article_category_map(article_df)
    global_hot_items = build_global_hot_items(click)
    category_hot_items = build_category_hot_items(click, article_df)

    recall_df = build_recall_result(
        query=query,
        user_item_history=user_item_history,
        article_category_map=article_category_map,
        category_hot_items=category_hot_items,
        global_hot_items=global_hot_items,
        recall_item_num=args.recall_item_num,
    )
    recall_df = add_recall_label(recall_df=recall_df, query_df=query)

    recall_path = mode_dir / "recall_hot.pkl"
    recall_df.to_pickle(recall_path)

    eval_topks = parse_topks(topks=args.eval_topks, recall_item_num=args.recall_item_num)
    metrics = evaluate_recall(recall_df=recall_df, query_df=query, topks=eval_topks)

    print(f"mode: {args.mode}")
    print(f"recall shape: {recall_df.shape}")
    print(f"saved recall to: {recall_path}")
    print(metrics)


if __name__ == "__main__":
    main()

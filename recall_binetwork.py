import argparse
import math
import pickle
from collections import defaultdict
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
DEFAULT_SIM_ITEM_TOPK = 200
DEFAULT_RECALL_ITEM_NUM = 50
DEFAULT_EVAL_TOPKS = "5,10,20,50"


I2ISim = Dict[int, List[Tuple[int, float]]]


def load_data(data_dir: str, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    mode_dir = Path(data_dir) / mode
    click = pd.read_pickle(mode_dir / "click.pkl")
    query = pd.read_pickle(mode_dir / "query.pkl")
    return click, query, mode_dir


def build_user_item_history(click: pd.DataFrame) -> Dict[int, List[int]]:
    # click 已经在 data.py 中按用户和点击时间排序，这里直接聚合成用户行为序列。
    return click.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()


def build_binetwork_sim(user_item_history: Dict[int, List[int]], sim_item_topk: int) -> I2ISim:
    # binetwork 使用无方向共现网络，不考虑两次点击的距离和先后顺序。
    i2i_sim = defaultdict(lambda: defaultdict(float))
    item_cnt = defaultdict(int)

    for item_list in tqdm(user_item_history.values(), desc="building binetwork sim"):
        seq_len = len(item_list)
        if seq_len <= 1:
            for item_id in item_list:
                item_cnt[item_id] += 1
            continue

        # 长序列用户会产生更多共现对，这里降低单个长序列用户的贡献。
        user_weight = 1.0 / math.log(seq_len + 1)
        unique_items = list(dict.fromkeys(item_list))

        for item_i in unique_items:
            item_cnt[item_i] += 1
            for item_j in unique_items:
                if item_i == item_j:
                    continue
                i2i_sim[item_i][item_j] += user_weight

    # 使用物品热门程度归一化，降低热门新闻和所有新闻都共现带来的影响。
    normalized_sim = {}
    for item_i, related_items in tqdm(i2i_sim.items(), desc="normalizing binetwork sim"):
        sim_scores = []
        for item_j, score in related_items.items():
            score = score / math.sqrt(item_cnt[item_i] * item_cnt[item_j])
            sim_scores.append((item_j, score))

        normalized_sim[item_i] = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:sim_item_topk]

    return normalized_sim


def save_pickle(obj, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_or_build_i2i_sim(
    user_item_history: Dict[int, List[int]],
    sim_path: Path,
    rebuild_sim: bool,
    sim_item_topk: int,
) -> I2ISim:
    if sim_path.exists() and not rebuild_sim:
        print(f"load binetwork sim from: {sim_path}")
        return load_pickle(sim_path)

    i2i_sim = build_binetwork_sim(user_item_history=user_item_history, sim_item_topk=sim_item_topk)
    save_pickle(i2i_sim, sim_path)
    print(f"save binetwork sim to: {sim_path}")
    return i2i_sim


def recall_one_user(item_list: List[int], i2i_sim: I2ISim, recall_item_num: int) -> List[Tuple[int, float]]:
    if not item_list:
        return []

    # binetwork 只用用户最后一次点击触发召回。
    last_item = item_list[-1]
    clicked_items = set(item_list)
    recall_items = []

    for sim_item_id, sim_score in i2i_sim.get(last_item, []):
        if sim_item_id in clicked_items:
            continue
        recall_items.append((sim_item_id, sim_score))
        if len(recall_items) >= recall_item_num:
            break

    return recall_items


def build_recall_result(
    query: pd.DataFrame,
    user_item_history: Dict[int, List[int]],
    i2i_sim: I2ISim,
    recall_item_num: int,
) -> pd.DataFrame:
    rows = []
    query_users = query[USER_COL].drop_duplicates().tolist()

    for user_id in tqdm(query_users, desc="recalling binetwork"):
        item_list = user_item_history.get(user_id, [])
        recall_items = recall_one_user(item_list=item_list, i2i_sim=i2i_sim, recall_item_num=recall_item_num)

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run binetwork recall for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--sim-item-topk", type=int, default=DEFAULT_SIM_ITEM_TOPK)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--rebuild-sim", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    click, query, mode_dir = load_data(data_dir=args.data_dir, mode=args.mode)
    user_item_history = build_user_item_history(click)

    sim_path = mode_dir / "binetwork_i2i_sim.pkl"
    i2i_sim = load_or_build_i2i_sim(
        user_item_history=user_item_history,
        sim_path=sim_path,
        rebuild_sim=args.rebuild_sim,
        sim_item_topk=args.sim_item_topk,
    )

    recall_df = build_recall_result(
        query=query,
        user_item_history=user_item_history,
        i2i_sim=i2i_sim,
        recall_item_num=args.recall_item_num,
    )
    recall_df = add_recall_label(recall_df=recall_df, query_df=query)

    recall_path = mode_dir / "recall_binetwork.pkl"
    recall_df.to_pickle(recall_path)

    eval_topks = parse_topks(topks=args.eval_topks, recall_item_num=args.recall_item_num)
    metrics = evaluate_recall(recall_df=recall_df, query_df=query, topks=eval_topks)
    print(f"mode: {args.mode}")
    print(f"recall shape: {recall_df.shape}")
    print(f"saved recall to: {recall_path}")
    print(metrics)


if __name__ == "__main__":
    main()

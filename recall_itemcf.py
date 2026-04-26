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
DEFAULT_RECENT_ITEM_NUM = 2
DEFAULT_SIM_ITEM_TOPK = 200
DEFAULT_RECALL_ITEM_NUM = 100
DEFAULT_EVAL_TOPKS = "5,10,20,100"
DEFAULT_FORWARD_WEIGHT = 1.0
DEFAULT_BACKWARD_WEIGHT = 0.7
DEFAULT_DISTANCE_DECAY = 0.9
RECENT_CLICK_DECAY = 0.9


I2ISim = Dict[int, List[Tuple[int, float]]]


def load_data(data_dir: str, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    mode_dir = Path(data_dir) / mode
    click = pd.read_pickle(mode_dir / "click.pkl")
    query = pd.read_pickle(mode_dir / "query.pkl")
    return click, query, mode_dir


def build_user_item_history(click: pd.DataFrame) -> Dict[int, List[int]]:
    # click 在 data.py 中已经按 user_id、click_timestamp 排序，这里直接按顺序聚合。
    user_item_history = click.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()
    return user_item_history


def build_itemcf_sim(
    user_item_history: Dict[int, List[int]],
    forward_weight: float,
    backward_weight: float,
    distance_decay: float,
    sim_item_topk: int,
) -> I2ISim:
    # i2i_sim 保存有方向的物品相似度，item_cnt 用于后续归一化。
    i2i_sim = defaultdict(lambda: defaultdict(float))
    item_cnt = defaultdict(int)

    for item_list in tqdm(user_item_history.values(), desc="building itemcf sim"):
        seq_len = len(item_list)
        if seq_len <= 1:
            for item_id in item_list:
                item_cnt[item_id] += 1
            continue

        user_weight = 1.0 / math.log(seq_len + 1)
        for loc_i, item_i in enumerate(item_list):
            item_cnt[item_i] += 1
            for loc_j, item_j in enumerate(item_list):
                if item_i == item_j:
                    continue

                # 距离越远，两个新闻的共现贡献越小。
                distance = abs(loc_i - loc_j)
                distance_weight = distance_decay ** max(distance - 1, 0)

                # 顺序权重让“先点 A 后点 B”时 sim(A,B) 高于 sim(B,A)。
                direction_weight = forward_weight if loc_j > loc_i else backward_weight
                i2i_sim[item_i][item_j] += direction_weight * distance_weight * user_weight

    # 使用物品出现次数做归一化，并只保留每个物品最相似的 topK 个邻居。
    normalized_sim = {}
    for item_i, related_items in tqdm(i2i_sim.items(), desc="normalizing itemcf sim"):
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
    forward_weight: float,
    backward_weight: float,
    distance_decay: float,
    sim_item_topk: int,
) -> I2ISim:
    if sim_path.exists() and not rebuild_sim:
        print(f"load itemcf sim from: {sim_path}")
        return load_pickle(sim_path)

    i2i_sim = build_itemcf_sim(
        user_item_history=user_item_history,
        forward_weight=forward_weight,
        backward_weight=backward_weight,
        distance_decay=distance_decay,
        sim_item_topk=sim_item_topk,
    )
    save_pickle(i2i_sim, sim_path)
    print(f"save itemcf sim to: {sim_path}")
    return i2i_sim


def recall_one_user(
    item_list: List[int],
    i2i_sim: I2ISim,
    recent_item_num: int,
    recall_item_num: int,
) -> List[Tuple[int, float]]:
    # 只使用用户最近点击的若干新闻触发 itemcf 召回。
    recent_items = item_list[-recent_item_num:]
    clicked_items = set(item_list)
    item_score = defaultdict(float)

    for distance_from_latest, item_id in enumerate(reversed(recent_items)):
        # 越新的点击越能代表用户当前兴趣，使用指数衰减降低更早点击的召回贡献。
        recent_click_weight = RECENT_CLICK_DECAY ** distance_from_latest
        for sim_item_id, sim_score in i2i_sim.get(item_id, []):
            if sim_item_id in clicked_items:
                continue
            item_score[sim_item_id] += sim_score * recent_click_weight

    return sorted(item_score.items(), key=lambda x: x[1], reverse=True)[:recall_item_num]


def build_recall_result(
    query: pd.DataFrame,
    user_item_history: Dict[int, List[int]],
    i2i_sim: I2ISim,
    recent_item_num: int,
    recall_item_num: int,
) -> pd.DataFrame:
    rows = []
    query_users = query[USER_COL].drop_duplicates().tolist()

    for user_id in tqdm(query_users, desc="recalling itemcf"):
        item_list = user_item_history.get(user_id, [])
        if not item_list:
            continue

        recall_items = recall_one_user(
            item_list=item_list,
            i2i_sim=i2i_sim,
            recent_item_num=recent_item_num,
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

    # 评估 K 不能超过当前召回上限，否则指标含义会不一致。
    return sorted({topk for topk in eval_topks if 0 < topk <= recall_item_num})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run itemcf recall for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--recent-item-num", type=int, default=DEFAULT_RECENT_ITEM_NUM)
    parser.add_argument("--sim-item-topk", type=int, default=DEFAULT_SIM_ITEM_TOPK)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--forward-weight", type=float, default=DEFAULT_FORWARD_WEIGHT)
    parser.add_argument("--backward-weight", type=float, default=DEFAULT_BACKWARD_WEIGHT)
    parser.add_argument("--distance-decay", type=float, default=DEFAULT_DISTANCE_DECAY)
    parser.add_argument("--rebuild-sim", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    click, query, mode_dir = load_data(data_dir=args.data_dir, mode=args.mode)
    user_item_history = build_user_item_history(click)

    sim_path = mode_dir / "itemcf_i2i_sim.pkl"
    i2i_sim = load_or_build_i2i_sim(
        user_item_history=user_item_history,
        sim_path=sim_path,
        rebuild_sim=args.rebuild_sim,
        forward_weight=args.forward_weight,
        backward_weight=args.backward_weight,
        distance_decay=args.distance_decay,
        sim_item_topk=args.sim_item_topk,
    )

    recall_df = build_recall_result(
        query=query,
        user_item_history=user_item_history,
        i2i_sim=i2i_sim,
        recent_item_num=args.recent_item_num,
        recall_item_num=args.recall_item_num,
    )
    recall_df = add_recall_label(recall_df=recall_df, query_df=query)

    recall_path = mode_dir / "recall_itemcf.pkl"
    recall_df.to_pickle(recall_path)

    eval_topks = parse_topks(topks=args.eval_topks, recall_item_num=args.recall_item_num)
    metrics = evaluate_recall(recall_df=recall_df, query_df=query, topks=eval_topks)
    print(f"mode: {args.mode}")
    print(f"recall shape: {recall_df.shape}")
    print(f"saved recall to: {recall_path}")
    print(metrics)


if __name__ == "__main__":
    main()

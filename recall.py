import argparse
from pathlib import Path
from typing import List

import pandas as pd

from utils import ITEM_COL, LABEL_COL, RANK_COL, SCORE_COL, USER_COL, evaluate_recall


DEFAULT_DATA_DIR = "user_data"
DEFAULT_MODE = "offline"
DEFAULT_RECALL_ITEM_NUM = 100
DEFAULT_EVAL_TOPKS = "5,10,20,50,100"
DEFAULT_ITEMCF_WEIGHT = 1.0
DEFAULT_BINETWORK_WEIGHT = 1.0
DEFAULT_W2V_WEIGHT = 0.1
DEFAULT_YOUTUBEDNN_WEIGHT = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multi-recall results for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--itemcf-weight", type=float, default=DEFAULT_ITEMCF_WEIGHT)
    parser.add_argument("--binetwork-weight", type=float, default=DEFAULT_BINETWORK_WEIGHT)
    parser.add_argument("--w2v-weight", type=float, default=DEFAULT_W2V_WEIGHT)
    parser.add_argument("--youtubednn-weight", type=float, default=DEFAULT_YOUTUBEDNN_WEIGHT)
    return parser.parse_args()


def parse_topks(topks: str, recall_item_num: int) -> List[int]:
    eval_topks = []
    for topk in topks.split(","):
        topk = topk.strip()
        if not topk:
            continue
        eval_topks.append(int(topk))

    return sorted({topk for topk in eval_topks if 0 < topk <= recall_item_num})


def load_query(mode_dir: Path) -> pd.DataFrame:
    return pd.read_pickle(mode_dir / "query.pkl")


def load_single_recall(mode_dir: Path, file_name: str) -> pd.DataFrame:
    return pd.read_pickle(mode_dir / file_name)


def normalize_user_scores(recall_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    user_min = recall_df.groupby(USER_COL)[score_col].transform("min")
    user_max = recall_df.groupby(USER_COL)[score_col].transform("max")
    score_gap = user_max - user_min

    # 如果该用户这一路召回的候选分数都相同，统一记为 1，避免分母为 0。
    recall_df[score_col] = ((recall_df[score_col] - user_min) / score_gap.where(score_gap != 0, 1)).where(score_gap != 0, 1.0)
    return recall_df


def prepare_single_recall(
    recall_df: pd.DataFrame,
    source_name: str,
    weight: float,
) -> pd.DataFrame:
    score_col = f"{source_name}_score"
    recall_df = recall_df[[USER_COL, ITEM_COL, SCORE_COL, LABEL_COL]].copy()
    recall_df = recall_df.rename(columns={SCORE_COL: score_col})
    recall_df = normalize_user_scores(recall_df, score_col=score_col)
    recall_df[score_col] = (recall_df[score_col] * weight).astype("float32")
    recall_df[USER_COL] = recall_df[USER_COL].astype("int32")
    recall_df[ITEM_COL] = recall_df[ITEM_COL].astype("int32")
    recall_df[LABEL_COL] = recall_df[LABEL_COL].astype("Float32")

    # 每一路只保留自己的分数列，其它分数字段补 0，便于后面直接 concat + groupby sum。
    prepared_df = recall_df[[USER_COL, ITEM_COL, LABEL_COL]].copy()
    prepared_df["itemcf_score"] = 0.0
    prepared_df["binetwork_score"] = 0.0
    prepared_df["w2v_score"] = 0.0
    prepared_df["youtubeDNN_score"] = 0.0
    prepared_df[score_col] = recall_df[score_col].values
    prepared_df[["itemcf_score", "binetwork_score", "w2v_score", "youtubeDNN_score"]] = prepared_df[
        ["itemcf_score", "binetwork_score", "w2v_score", "youtubeDNN_score"]
    ].astype("float32")

    return prepared_df[
        [
            USER_COL,
            ITEM_COL,
            LABEL_COL,
            "itemcf_score",
            "binetwork_score",
            "w2v_score",
            "youtubeDNN_score",
        ]
    ]


def merge_recalls(
    itemcf_df: pd.DataFrame,
    binetwork_df: pd.DataFrame,
    w2v_df: pd.DataFrame,
    youtubednn_df: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    itemcf_prepared = prepare_single_recall(itemcf_df, "itemcf", args.itemcf_weight)
    binetwork_prepared = prepare_single_recall(binetwork_df, "binetwork", args.binetwork_weight)
    w2v_prepared = prepare_single_recall(w2v_df, "w2v", args.w2v_weight)
    youtubednn_prepared = prepare_single_recall(
        youtubednn_df,
        "youtubeDNN",
        args.youtubednn_weight,
    )

    recall_final = pd.concat(
        [itemcf_prepared, binetwork_prepared, w2v_prepared, youtubednn_prepared],
        ignore_index=True,
        sort=False,
    )

    merged_df = (
        recall_final.groupby([USER_COL, ITEM_COL], as_index=False)
        .agg(
            {
                "itemcf_score": "sum",
                "binetwork_score": "sum",
                "w2v_score": "sum",
                "youtubeDNN_score": "sum",
                LABEL_COL: "max",
            }
        )
    )
    merged_df[LABEL_COL] = merged_df[LABEL_COL].astype("Float32")
    merged_df["merge_score"] = (
        merged_df["itemcf_score"]
        + merged_df["binetwork_score"]
        + merged_df["w2v_score"]
        + merged_df["youtubeDNN_score"]
    ).astype("float32")

    merged_df = merged_df.sort_values(
        [USER_COL, "merge_score", ITEM_COL],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    merged_df[RANK_COL] = (merged_df.groupby(USER_COL).cumcount() + 1).astype("int32")
    merged_df = merged_df[merged_df[RANK_COL] <= args.recall_item_num].copy()

    return merged_df


def save_recalls(merged_df: pd.DataFrame, mode_dir: Path) -> None:
    merged_df.to_pickle(mode_dir / "recall_merged.pkl")


def main() -> None:
    args = parse_args()
    mode_dir = Path(args.data_dir) / args.mode
    query_df = load_query(mode_dir)

    itemcf_df = load_single_recall(mode_dir, "recall_itemcf.pkl")
    binetwork_df = load_single_recall(mode_dir, "recall_binetwork.pkl")
    w2v_df = load_single_recall(mode_dir, "recall_w2v.pkl")
    youtubednn_df = load_single_recall(mode_dir, "recall_youtubeDNN.pkl")

    merged_df = merge_recalls(
        itemcf_df=itemcf_df,
        binetwork_df=binetwork_df,
        w2v_df=w2v_df,
        youtubednn_df=youtubednn_df,
        args=args,
    )
    save_recalls(merged_df=merged_df, mode_dir=mode_dir)

    eval_df = merged_df[[USER_COL, ITEM_COL, "merge_score", RANK_COL, LABEL_COL]].rename(columns={"merge_score": SCORE_COL})
    eval_topks = parse_topks(args.eval_topks, args.recall_item_num)
    metrics = evaluate_recall(recall_df=eval_df, query_df=query_df, topks=eval_topks)

    print(f"mode: {args.mode}")
    print(f"merged recall shape: {merged_df.shape}")
    print(f"saved merged recall to: {mode_dir / 'recall_merged.pkl'}")
    print(metrics)


if __name__ == "__main__":
    main()

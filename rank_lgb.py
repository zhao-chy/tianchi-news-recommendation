import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from utils import ITEM_COL, LABEL_COL, RANK_COL, SCORE_COL, USER_COL, evaluate_recall


DEFAULT_DATA_DIR = "user_data"
DEFAULT_MODE = "offline"
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_SEED = 2020
DEFAULT_EVAL_TOPKS = "5,10,20,50,100"
DEFAULT_NUM_BOOST_ROUND = 500
DEFAULT_EARLY_STOPPING_ROUNDS = 50
DEFAULT_LEARNING_RATE = 0.05
DEFAULT_NUM_LEAVES = 31
DEFAULT_MIN_DATA_IN_LEAF = 20
DEFAULT_FEATURE_FRACTION = 0.8
DEFAULT_BAGGING_FRACTION = 0.8
DEFAULT_BAGGING_FREQ = 1

DROP_COLS = [USER_COL, ITEM_COL, LABEL_COL]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM ranker with 5-fold user CV.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--mode", choices=["all", "offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--num-boost-round", type=int, default=DEFAULT_NUM_BOOST_ROUND)
    parser.add_argument("--early-stopping-rounds", type=int, default=DEFAULT_EARLY_STOPPING_ROUNDS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--num-leaves", type=int, default=DEFAULT_NUM_LEAVES)
    parser.add_argument("--min-data-in-leaf", type=int, default=DEFAULT_MIN_DATA_IN_LEAF)
    parser.add_argument("--feature-fraction", type=float, default=DEFAULT_FEATURE_FRACTION)
    parser.add_argument("--bagging-fraction", type=float, default=DEFAULT_BAGGING_FRACTION)
    parser.add_argument("--bagging-freq", type=int, default=DEFAULT_BAGGING_FREQ)
    return parser.parse_args()


def parse_topks(topks: str) -> List[int]:
    return sorted({int(topk.strip()) for topk in topks.split(",") if topk.strip()})


def load_data(data_dir: str) -> Tuple[Path, Path]:
    offline_dir = Path(data_dir) / "offline"
    online_dir = Path(data_dir) / "online"
    return offline_dir, online_dir


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns if col not in DROP_COLS]


def build_group(df: pd.DataFrame) -> np.ndarray:
    # LightGBM 排序任务需要知道每个用户对应多少候选样本。
    return df.groupby(USER_COL).size().to_numpy()


def get_lgb_params(args: argparse.Namespace) -> Dict:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10, 20, 50, 100],
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": args.bagging_freq,
        "verbosity": -1,
        "seed": args.random_seed,
    }


def save_json(data: Dict, path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def train_one_fold(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: List[str],
    params: Dict,
    args: argparse.Namespace,
) -> lgb.Booster:
    # 排序任务按用户分组，因此训练前先按 user 排好，保证 group 信息和样本顺序一致。
    train_df = train_df.sort_values([USER_COL, ITEM_COL]).reset_index(drop=True)
    valid_df = valid_df.sort_values([USER_COL, ITEM_COL]).reset_index(drop=True)

    train_dataset = lgb.Dataset(
        train_df[feature_cols],
        label=train_df[LABEL_COL].astype(np.float32),
        group=build_group(train_df),
        free_raw_data=False,
    )
    valid_dataset = lgb.Dataset(
        valid_df[feature_cols],
        label=valid_df[LABEL_COL].astype(np.float32),
        group=build_group(valid_df),
        free_raw_data=False,
    )

    model = lgb.train(
        params=params,
        train_set=train_dataset,
        num_boost_round=args.num_boost_round,
        valid_sets=[valid_dataset],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds), lgb.log_evaluation(50)],
    )
    return model


def predict_with_model(
    model: lgb.Booster,
    df: pd.DataFrame,
    feature_cols: List[str],
) -> pd.DataFrame:
    # 预测后对每个用户的候选文章重新排序，并生成 rank，便于后续评估和提交。
    pred_df = df[[USER_COL, ITEM_COL, LABEL_COL]].copy()
    pred_df[SCORE_COL] = model.predict(df[feature_cols], num_iteration=model.best_iteration)
    pred_df = pred_df.sort_values([USER_COL, SCORE_COL, ITEM_COL], ascending=[True, False, True]).reset_index(drop=True)
    pred_df[RANK_COL] = pred_df.groupby(USER_COL).cumcount() + 1
    return pred_df


def build_oof_metrics(oof_df: pd.DataFrame, offline_query: pd.DataFrame, eval_topks: List[int]) -> Dict[str, float]:
    return evaluate_recall(recall_df=oof_df, query_df=offline_query, topks=eval_topks)


def save_fold_model(model: lgb.Booster, model_dir: Path, fold_id: int) -> Path:
    model_path = model_dir / f"rank_lgb_fold{fold_id}.txt"
    model.save_model(str(model_path))
    return model_path


def load_fold_models(model_dir: Path, n_splits: int) -> List[lgb.Booster]:
    # online 模式不再训练，直接复用 offline 阶段落盘的 5 个模型。
    models = []
    for fold_id in range(1, n_splits + 1):
        model_path = model_dir / f"rank_lgb_fold{fold_id}.txt"
        if not model_path.exists():
            raise FileNotFoundError(f"model file not found: {model_path}")
        models.append(lgb.Booster(model_file=str(model_path)))
    return models


def average_online_predictions(pred_list: List[pd.DataFrame]) -> pd.DataFrame:
    # 线上阶段对 5 个模型的分数做简单平均，得到更稳一点的集成结果。
    concat_df = pd.concat(pred_list, ignore_index=True)
    online_pred = (
        concat_df.groupby([USER_COL, ITEM_COL], as_index=False)[SCORE_COL]
        .mean()
    )
    online_pred[LABEL_COL] = pd.NA
    online_pred = online_pred.sort_values([USER_COL, SCORE_COL, ITEM_COL], ascending=[True, False, True]).reset_index(drop=True)
    online_pred[RANK_COL] = online_pred.groupby(USER_COL).cumcount() + 1
    return online_pred


def build_online_result(
    online_pred: pd.DataFrame,
    online_query: pd.DataFrame,
    topk: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    # 先截取每个测试用户前 topk 个候选，再转成提交常用的宽表形式。
    topk_pred = online_pred[online_pred[RANK_COL] <= topk][[USER_COL, ITEM_COL, RANK_COL]].copy()
    result_df = (
        topk_pred.pivot(index=USER_COL, columns=RANK_COL, values=ITEM_COL)
        .rename(columns={rank: f"article_{rank}" for rank in range(1, topk + 1)})
        .reset_index()
    )
    result_df.columns.name = None

    target_users = online_query[[USER_COL]].drop_duplicates().copy()
    result_df = target_users.merge(result_df, on=USER_COL, how="left")

    article_cols = [f"article_{rank}" for rank in range(1, topk + 1)]
    for col in article_cols:
        if col not in result_df.columns:
            result_df[col] = pd.NA
    result_df = result_df[[USER_COL] + article_cols]

    pred_user_num = online_pred[USER_COL].nunique()
    result_cnt = result_df[article_cols].notna().sum(axis=1)
    stats = {
        "topk": topk,
        "total_test_user_num": int(target_users[USER_COL].nunique()),
        "pred_user_num": int(pred_user_num),
        "missing_user_num": int((result_cnt == 0).sum()),
        "incomplete_topk_user_num": int(((result_cnt > 0) & (result_cnt < topk)).sum()),
        "complete_topk_user_num": int((result_cnt == topk).sum()),
    }
    return result_df, stats


def run_offline(
    offline_dir: Path,
    online_dir: Path,
    args: argparse.Namespace,
) -> Tuple[List[str], List[Dict], Dict[str, float]]:
    # offline 使用带标签的验证用户候选做 5 折训练，同时顺手产出线上预测分数。
    offline_feature = pd.read_pickle(offline_dir / "rank_feature.pkl")
    offline_query = pd.read_pickle(offline_dir / "query.pkl")
    online_feature = pd.read_pickle(online_dir / "rank_feature.pkl")

    feature_cols = get_feature_cols(offline_feature)
    params = get_lgb_params(args)
    eval_topks = parse_topks(args.eval_topks)

    model_dir = offline_dir / "rank_lgb_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    user_ids = offline_feature[USER_COL].drop_duplicates().to_numpy()
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_seed)

    oof_list = []
    online_pred_list = []
    fold_summary = []

    for fold_id, (train_idx, valid_idx) in enumerate(kf.split(user_ids), start=1):
        # 这里按用户切折，避免同一个用户的候选同时出现在训练集和验证集中。
        train_users = set(user_ids[train_idx])
        valid_users = set(user_ids[valid_idx])

        train_df = offline_feature[offline_feature[USER_COL].isin(train_users)].copy()
        valid_df = offline_feature[offline_feature[USER_COL].isin(valid_users)].copy()

        model = train_one_fold(
            train_df=train_df,
            valid_df=valid_df,
            feature_cols=feature_cols,
            params=params,
            args=args,
        )
        model_path = save_fold_model(model=model, model_dir=model_dir, fold_id=fold_id)

        valid_pred = predict_with_model(model=model, df=valid_df, feature_cols=feature_cols)
        oof_list.append(valid_pred)

        online_pred = predict_with_model(model=model, df=online_feature, feature_cols=feature_cols)
        online_pred_list.append(online_pred[[USER_COL, ITEM_COL, SCORE_COL]])

        fold_summary.append(
            {
                "fold": fold_id,
                "train_user_num": len(train_users),
                "valid_user_num": len(valid_users),
                "best_iteration": model.best_iteration,
                "model_path": str(model_path),
            }
        )

    offline_oof = pd.concat(oof_list, ignore_index=True)
    offline_oof = offline_oof.sort_values([USER_COL, SCORE_COL, ITEM_COL], ascending=[True, False, True]).reset_index(drop=True)
    offline_oof[RANK_COL] = offline_oof.groupby(USER_COL).cumcount() + 1

    # 线下 5 折模型对线上候选都打一遍分，再做均值集成。
    online_pred = average_online_predictions(online_pred_list)
    oof_metrics = build_oof_metrics(offline_oof, offline_query, eval_topks)

    offline_oof_path = offline_dir / "rank_lgb_oof.pkl"
    online_pred_path = online_dir / "rank_lgb_pred.pkl"
    summary_path = offline_dir / "rank_lgb_summary.json"

    offline_oof.to_pickle(offline_oof_path)
    online_pred.to_pickle(online_pred_path)
    save_json(
        {
            "mode": "offline",
            "params": params,
            "feature_cols": feature_cols,
            "fold_summary": fold_summary,
            "oof_metrics": oof_metrics,
        },
        summary_path,
    )

    print(f"offline oof shape: {offline_oof.shape}")
    print(f"online pred shape: {online_pred.shape}")
    print(f"saved offline oof to: {offline_oof_path}")
    print(f"saved online pred to: {online_pred_path}")
    print(f"saved summary to: {summary_path}")
    print(oof_metrics)

    return feature_cols, fold_summary, oof_metrics


def run_online(
    offline_dir: Path,
    online_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    # online 模式依赖 offline 阶段已经训练好的模型和保存下来的特征列清单。
    summary_path = offline_dir / "rank_lgb_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary file not found: {summary_path}")

    summary = load_json(summary_path)
    feature_cols = summary["feature_cols"]
    model_dir = offline_dir / "rank_lgb_models"
    models = load_fold_models(model_dir=model_dir, n_splits=args.n_splits)

    online_feature = pd.read_pickle(online_dir / "rank_feature.pkl")
    online_query = pd.read_pickle(online_dir / "query.pkl")
    missing_cols = [col for col in feature_cols if col not in online_feature.columns]
    if missing_cols:
        raise ValueError(f"online feature is missing columns: {missing_cols}")

    online_pred_list = []
    for model in models:
        online_pred = predict_with_model(model=model, df=online_feature, feature_cols=feature_cols)
        online_pred_list.append(online_pred[[USER_COL, ITEM_COL, SCORE_COL]])

    online_pred = average_online_predictions(online_pred_list)
    online_pred_path = online_dir / "rank_lgb_pred.pkl"
    online_result, online_result_stats = build_online_result(online_pred=online_pred, online_query=online_query, topk=5)
    online_result_path = online_dir / "rank_lgb_result.csv"
    online_result_stats_path = online_dir / "rank_lgb_result_stats.json"

    online_pred.to_pickle(online_pred_path)
    online_result.to_csv(online_result_path, index=False, encoding="utf-8-sig")
    save_json(online_result_stats, online_result_stats_path)

    print(f"online pred shape: {online_pred.shape}")
    print(f"loaded summary from: {summary_path}")
    print(f"loaded models from: {model_dir}")
    print(f"saved online pred to: {online_pred_path}")
    print(f"saved online result to: {online_result_path}")
    print(f"saved online result stats to: {online_result_stats_path}")
    print(online_result_stats)

    return online_pred


def main() -> None:
    args = parse_args()
    offline_dir, online_dir = load_data(args.data_dir)

    if args.mode in {"all", "offline"}:
        run_offline(offline_dir=offline_dir, online_dir=online_dir, args=args)

    if args.mode == "online":
        run_online(offline_dir=offline_dir, online_dir=online_dir, args=args)


if __name__ == "__main__":
    main()

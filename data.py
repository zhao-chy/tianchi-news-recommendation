import argparse
from pathlib import Path
from typing import Tuple

import pandas as pd


DEFAULT_TRAIN_PATH = "../data/train_click_log.csv"
DEFAULT_TEST_PATH = "../data/testA_click_log.csv"
DEFAULT_OUTPUT_DIR = "user_data"
DEFAULT_VALID_USER_NUM = 50000
DEFAULT_RANDOM_SEED = 2020

USER_COL = "user_id"
ITEM_COL = "click_article_id"
TIME_COL = "click_timestamp"
UNKNOWN_ITEM_ID = -1


def read_click_logs(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 读取训练集和测试集的原始点击日志。
    train_click = pd.read_csv(train_path)
    test_click = pd.read_csv(test_path)
    return train_click, test_click


def sort_click(click: pd.DataFrame) -> pd.DataFrame:
    # 统一按用户和点击时间排序，方便后续召回和特征构造直接复用。
    sort_cols = [USER_COL, TIME_COL]
    if "_row_id" in click.columns:
        sort_cols.append("_row_id")

    return click.sort_values(sort_cols).reset_index(drop=True)


def build_test_query(test_click: pd.DataFrame) -> pd.DataFrame:
    # 测试集用户的下次点击未知，用 -1 占位。
    test_users = test_click[[USER_COL]].drop_duplicates().copy()
    test_users[ITEM_COL] = UNKNOWN_ITEM_ID
    return test_users[[USER_COL, ITEM_COL]]


def build_online_data(train_click: pd.DataFrame, test_click: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 线上模式直接使用 train + test 的全部历史点击。
    click = pd.concat([train_click, test_click], ignore_index=True)
    click = sort_click(click)
    query = build_test_query(test_click)
    return click, query


def sample_valid_users(train_click: pd.DataFrame, valid_user_num: int, random_seed: int) -> pd.Series:
    # 从全部训练用户中固定随机采样，保证线下结果可复现。
    train_users = pd.Series(train_click[USER_COL].unique())
    sample_num = min(valid_user_num, len(train_users))
    return train_users.sample(n=sample_num, random_state=random_seed).reset_index(drop=True)


def build_offline_data(
    train_click: pd.DataFrame,
    test_click: pd.DataFrame,
    valid_user_num: int,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_click = train_click.copy()
    # 增加行号，便于准确移除验证用户的最后一条点击行为。
    train_click["_row_id"] = range(len(train_click))

    valid_users = sample_valid_users(train_click, valid_user_num, random_seed)
    valid_user_set = set(valid_users.tolist())

    # 找出验证用户的最后一次点击，作为线下模式中的真实标签。
    valid_click = train_click[train_click[USER_COL].isin(valid_user_set)].copy()
    valid_click = sort_click(valid_click)
    valid_last_click = valid_click.groupby(USER_COL, as_index=False).tail(1)

    valid_last_row_ids = set(valid_last_click["_row_id"].tolist())
    # 从训练点击历史中移除最后一次点击，只保留标签行为之前的历史序列。
    train_history = train_click[~train_click["_row_id"].isin(valid_last_row_ids)].copy()

    # offline query 只保留有真实标签的验证用户，线下调参时不再额外处理 test 用户。
    valid_query = valid_last_click[[USER_COL, ITEM_COL]].copy()
    query = valid_query.sort_values(USER_COL).reset_index(drop=True)

    train_history = train_history.drop(columns=["_row_id"])
    # offline click 仍保留 train 历史和 test 历史，尽量贴近线上环境。
    click = pd.concat([train_history, test_click], ignore_index=True)
    click = sort_click(click)

    return click, query


def save_data(click: pd.DataFrame, query: pd.DataFrame, output_dir: str, mode: str) -> Path:
    # 按模式分别落盘，避免线上和线下数据互相覆盖。
    mode_dir = Path(output_dir) / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    click.to_pickle(mode_dir / "click.pkl")
    query.to_pickle(mode_dir / "query.pkl")

    return mode_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build click and query data for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--train-path", default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", default=DEFAULT_TEST_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--valid-user-num", type=int, default=DEFAULT_VALID_USER_NUM)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_click, test_click = read_click_logs(args.train_path, args.test_path)

    if args.mode == "offline":
        # 线下模式生成带真实标签的验证 query。
        click, query = build_offline_data(
            train_click=train_click,
            test_click=test_click,
            valid_user_num=args.valid_user_num,
            random_seed=args.random_seed,
        )
    else:
        # 线上模式只保留测试用户作为待预测 query。
        click, query = build_online_data(train_click=train_click, test_click=test_click)

    output_path = save_data(click, query, args.output_dir, args.mode)

    print(f"mode: {args.mode}")
    print(f"click shape: {click.shape}")
    print(f"query shape: {query.shape}")
    print(f"saved to: {output_path}")


if __name__ == "__main__":
    main()

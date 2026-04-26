import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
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
DEFAULT_VECTOR_SIZE = 256
DEFAULT_WINDOW = 3
DEFAULT_MIN_COUNT = 1
DEFAULT_SG = 1
DEFAULT_NEGATIVE = 5
DEFAULT_EPOCHS = 1
DEFAULT_WORKERS = 10
DEFAULT_RECALL_ITEM_NUM = 50
DEFAULT_FAISS_SEARCH_TOPK = 200
DEFAULT_FAISS_BATCH_SIZE = 4096
DEFAULT_EVAL_TOPKS = "5,10,20,50"


def load_data(data_dir: str, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    mode_dir = Path(data_dir) / mode
    click = pd.read_pickle(mode_dir / "click.pkl")
    query = pd.read_pickle(mode_dir / "query.pkl")
    return click, query, mode_dir


def build_user_item_history(click: pd.DataFrame) -> Dict[int, List[int]]:
    # click 已经按用户和时间排序，直接聚合即可得到训练和召回所需的行为序列。
    return click.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()


def build_w2v_sentences(user_item_history: Dict[int, List[int]]) -> List[List[str]]:
    # Word2Vec 训练时使用字符串 token，避免物品 id 类型不一致带来的查找问题。
    return [[str(item_id) for item_id in item_list] for item_list in user_item_history.values() if item_list]


def train_word2vec(sentences: List[List[str]], args: argparse.Namespace) -> Word2Vec:
    return Word2Vec(
        sentences=sentences,
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        sg=args.sg,
        negative=args.negative,
        epochs=args.epochs,
        workers=args.workers,
    )


def save_pickle(obj, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def build_item_embeddings(model: Word2Vec) -> Dict[int, np.ndarray]:
    item_emb = {}
    for item_token in model.wv.index_to_key:
        item_emb[int(item_token)] = model.wv[item_token].astype(np.float32)
    return item_emb


def load_or_train_w2v(
    user_item_history: Dict[int, List[int]],
    mode_dir: Path,
    args: argparse.Namespace,
) -> Dict[int, np.ndarray]:
    model_path = mode_dir / "w2v.model"
    emb_path = mode_dir / "w2v_item_emb.pkl"

    if model_path.exists() and emb_path.exists() and not args.retrain_model:
        print(f"load w2v item embeddings from: {emb_path}")
        return load_pickle(emb_path)

    sentences = build_w2v_sentences(user_item_history)
    model = train_word2vec(sentences=sentences, args=args)
    item_emb = build_item_embeddings(model)

    model.save(str(model_path))
    save_pickle(item_emb, emb_path)
    print(f"save w2v model to: {model_path}")
    print(f"save w2v item embeddings to: {emb_path}")
    return item_emb


def build_faiss_index(item_emb: Dict[int, np.ndarray]) -> Tuple[faiss.IndexFlatIP, List[int], Dict[int, int]]:
    # item_ids 固定了 FAISS 向量下标和真实新闻 id 之间的对应关系。
    # 例如 item_ids[10] = 12345，表示 FAISS 返回的下标 10 对应新闻 12345。
    item_ids = list(item_emb.keys())

    # 按 item_ids 的顺序把所有 item embedding 堆成二维矩阵：
    # shape = [item_num, vector_size]，每一行是一篇新闻的向量。
    emb_matrix = np.vstack([item_emb[item_id] for item_id in item_ids]).astype(np.float32)

    # 对每个 item 向量做 L2 归一化，使每个向量的模长变成 1。
    # 归一化之后，两个向量的内积就等价于 cosine 相似度。
    faiss.normalize_L2(emb_matrix)

    # IndexFlatIP 是精确的内积检索索引。
    # 因为上面已经做了 L2 归一化，所以这里检索到的是 cosine 最相似的 item。
    index = faiss.IndexFlatIP(emb_matrix.shape[1])
    index.add(emb_matrix)

    # 反向映射在需要通过新闻 id 找 FAISS 下标时使用，目前主要保留给后续扩展。
    item_to_index = {item_id: idx for idx, item_id in enumerate(item_ids)}
    return index, item_ids, item_to_index


def recall_one_user(
    item_list: List[int],
    item_emb: Dict[int, np.ndarray],
    index: faiss.IndexFlatIP,
    item_ids: List[int],
    recall_item_num: int,
    faiss_search_topk: int,
) -> List[Tuple[int, float]]:
    if not item_list:
        return []

    # w2v 这一路只用最后一个点击物品做向量检索。
    last_item = item_list[-1]
    if last_item not in item_emb:
        return []

    query_vec = item_emb[last_item].reshape(1, -1).astype(np.float32)
    faiss.normalize_L2(query_vec)

    search_topk = max(faiss_search_topk, recall_item_num)
    sim_scores, sim_indices = index.search(query_vec, search_topk)

    clicked_items = set(item_list)
    recall_items = []
    for sim_score, sim_index in zip(sim_scores[0], sim_indices[0]):
        if sim_index == -1:
            continue

        sim_item_id = item_ids[sim_index]
        if sim_item_id in clicked_items:
            continue

        recall_items.append((sim_item_id, float(sim_score)))
        if len(recall_items) >= recall_item_num:
            break

    return recall_items


def build_recall_result(
    query: pd.DataFrame,
    user_item_history: Dict[int, List[int]],
    item_emb: Dict[int, np.ndarray],
    index: faiss.IndexFlatIP,
    item_ids: List[int],
    recall_item_num: int,
    faiss_search_topk: int,
    faiss_batch_size: int,
) -> pd.DataFrame:
    rows = []
    query_users = query[USER_COL].drop_duplicates().tolist()

    batch_users = []
    batch_item_lists = []
    batch_vecs = []
    search_topk = max(faiss_search_topk, recall_item_num)

    def flush_batch() -> None:
        if not batch_users:
            return

        query_matrix = np.vstack(batch_vecs).astype(np.float32)
        faiss.normalize_L2(query_matrix)
        sim_scores, sim_indices = index.search(query_matrix, search_topk)

        for user_id, item_list, user_scores, user_indices in zip(
            batch_users,
            batch_item_lists,
            sim_scores,
            sim_indices,
        ):
            clicked_items = set(item_list)
            rank = 1
            for sim_score, sim_index in zip(user_scores, user_indices):
                if sim_index == -1:
                    continue

                sim_item_id = item_ids[sim_index]
                if sim_item_id in clicked_items:
                    continue

                rows.append(
                    {
                        USER_COL: user_id,
                        ITEM_COL: sim_item_id,
                        SCORE_COL: float(sim_score),
                        RANK_COL: rank,
                    }
                )
                rank += 1
                if rank > recall_item_num:
                    break

        batch_users.clear()
        batch_item_lists.clear()
        batch_vecs.clear()

    for user_id in tqdm(query_users, desc="recalling w2v"):
        item_list = user_item_history.get(user_id, [])
        if not item_list:
            continue

        last_item = item_list[-1]
        if last_item not in item_emb:
            continue

        batch_users.append(user_id)
        batch_item_lists.append(item_list)
        batch_vecs.append(item_emb[last_item])

        if len(batch_users) >= faiss_batch_size:
            flush_batch()

    flush_batch()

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
    parser = argparse.ArgumentParser(description="Run w2v recall for news recommendation.")
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--vector-size", type=int, default=DEFAULT_VECTOR_SIZE)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT)
    parser.add_argument("--sg", type=int, default=DEFAULT_SG)
    parser.add_argument("--negative", type=int, default=DEFAULT_NEGATIVE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--faiss-search-topk", type=int, default=DEFAULT_FAISS_SEARCH_TOPK)
    parser.add_argument("--faiss-batch-size", type=int, default=DEFAULT_FAISS_BATCH_SIZE)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--retrain-model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    click, query, mode_dir = load_data(data_dir=args.data_dir, mode=args.mode)
    user_item_history = build_user_item_history(click)

    item_emb = load_or_train_w2v(user_item_history=user_item_history, mode_dir=mode_dir, args=args)
    index, item_ids, _ = build_faiss_index(item_emb=item_emb)

    recall_df = build_recall_result(
        query=query,
        user_item_history=user_item_history,
        item_emb=item_emb,
        index=index,
        item_ids=item_ids,
        recall_item_num=args.recall_item_num,
        faiss_search_topk=args.faiss_search_topk,
        faiss_batch_size=args.faiss_batch_size,
    )
    recall_df = add_recall_label(recall_df=recall_df, query_df=query)

    recall_path = mode_dir / "recall_w2v.pkl"
    recall_df.to_pickle(recall_path)

    eval_topks = parse_topks(topks=args.eval_topks, recall_item_num=args.recall_item_num)
    metrics = evaluate_recall(recall_df=recall_df, query_df=query, topks=eval_topks)
    print(f"mode: {args.mode}")
    print(f"recall shape: {recall_df.shape}")
    print(f"saved recall to: {recall_path}")
    print(metrics)


if __name__ == "__main__":
    main()

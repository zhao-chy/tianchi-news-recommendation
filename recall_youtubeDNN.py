import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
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
DEFAULT_EMBED_DIM = 64
DEFAULT_HIDDEN_DIM = 64
DEFAULT_MAX_SEQ_LEN = 20
DEFAULT_BATCH_SIZE = 1024
DEFAULT_EPOCHS = 3
DEFAULT_LR = 1e-3
DEFAULT_RECALL_ITEM_NUM = 50
DEFAULT_FAISS_SEARCH_TOPK = 200
DEFAULT_FAISS_BATCH_SIZE = 2048
DEFAULT_EVAL_TOPKS = "5,10,20,50"
DEFAULT_NUM_WORKERS = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YouTubeDNN-style recall with in-batch negatives."
    )
    parser.add_argument("--mode", choices=["offline", "online"], default=DEFAULT_MODE)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--recall-item-num", type=int, default=DEFAULT_RECALL_ITEM_NUM)
    parser.add_argument("--faiss-search-topk", type=int, default=DEFAULT_FAISS_SEARCH_TOPK)
    parser.add_argument("--faiss-batch-size", type=int, default=DEFAULT_FAISS_BATCH_SIZE)
    parser.add_argument("--eval-topks", default=DEFAULT_EVAL_TOPKS)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--retrain-model", action="store_true")
    return parser.parse_args()


def load_data(data_dir: str, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    mode_dir = Path(data_dir) / mode
    click = pd.read_pickle(mode_dir / "click.pkl")
    query = pd.read_pickle(mode_dir / "query.pkl")
    return click, query, mode_dir


def build_user_item_history(click: pd.DataFrame) -> Dict[int, List[int]]:
    # click 已经按用户和时间排序，这里直接聚合成用户行为序列。
    return click.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()


def build_item_vocab(
    user_item_history: Dict[int, List[int]],
) -> Tuple[Dict[int, int], Dict[int, int]]:
    item_ids = sorted(
        {item_id for item_list in user_item_history.values() for item_id in item_list}
    )
    item_to_idx = {item_id: idx + 1 for idx, item_id in enumerate(item_ids)}
    idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}
    return item_to_idx, idx_to_item


def pad_sequence(
    item_list: List[int],
    item_to_idx: Dict[int, int],
    max_seq_len: int,
) -> List[int]:
    seq = [item_to_idx[item_id] for item_id in item_list[-max_seq_len:] if item_id in item_to_idx]
    if len(seq) < max_seq_len:
        seq = [0] * (max_seq_len - len(seq)) + seq
    return seq


def build_train_samples(
    user_item_history: Dict[int, List[int]],
    item_to_idx: Dict[int, int],
    max_seq_len: int,
) -> List[Tuple[List[int], int]]:
    samples = []
    # 用前缀序列预测下一次点击，构造训练样本。
    for item_list in user_item_history.values():
        if len(item_list) <= 1:
            continue
        for end_idx in range(1, len(item_list)):
            hist_items = item_list[:end_idx]
            target_item = item_list[end_idx]
            if target_item not in item_to_idx:
                continue
            seq = pad_sequence(
                hist_items,
                item_to_idx=item_to_idx,
                max_seq_len=max_seq_len,
            )
            samples.append((seq, item_to_idx[target_item]))
    return samples


class YouTubeDNNDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[int], int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        seq, target = self.samples[index]
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
        )


class YouTubeDNNModel(nn.Module):
    def __init__(self, item_num: int, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.item_embedding = nn.Embedding(item_num + 1, embed_dim, padding_idx=0)
        self.user_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def encode_user(self, seq: Tensor) -> Tensor:
        # 先对历史新闻 embedding 做平均池化，再过一层小 MLP 得到用户向量。
        seq_emb = self.item_embedding(seq)
        mask = (seq != 0).unsqueeze(-1).float()
        seq_sum = (seq_emb * mask).sum(dim=1)
        seq_len = mask.sum(dim=1).clamp(min=1.0)
        pooled_emb = seq_sum / seq_len
        user_emb = self.user_mlp(pooled_emb)
        return F.normalize(user_emb, dim=-1)

    def encode_item(self, item_idx: Tensor) -> Tensor:
        item_emb = self.item_embedding(item_idx)
        return F.normalize(item_emb, dim=-1)

    def forward(self, seq: Tensor, target: Tensor) -> Tensor:
        # in-batch negatives:
        # 当前 batch 里每条样本自己的 target 是正样本，其他 target 都当负样本。
        user_emb = self.encode_user(seq)
        item_emb = self.encode_item(target)
        logits = torch.matmul(user_emb, item_emb.t())
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)


def save_pickle(obj, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def train_model(
    train_samples: List[Tuple[List[int], int]],
    item_num: int,
    args: argparse.Namespace,
) -> "YouTubeDNNModel":
    if not train_samples:
        raise ValueError("No training samples were built for YouTubeDNN.")

    dataset = YouTubeDNNDataset(train_samples)
    drop_last = len(dataset) >= args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=drop_last,
    )

    model = YouTubeDNNModel(
        item_num=item_num,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        batch_num = 0
        for seq, target in tqdm(dataloader, desc=f"training youtubeDNN epoch {epoch + 1}"):
            optimizer.zero_grad()
            loss = model(seq, target)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            batch_num += 1

        avg_loss = epoch_loss / max(batch_num, 1)
        print(f"epoch {epoch + 1} avg_loss: {avg_loss:.6f}")

    return model


def build_item_embeddings(
    model: "YouTubeDNNModel",
    idx_to_item: Dict[int, int],
) -> Dict[int, np.ndarray]:
    # 把所有新闻一次性编码出来，后面统一交给 FAISS 建索引。
    model.eval()
    item_emb = {}
    with torch.no_grad():
        item_indices = list(idx_to_item.keys())
        item_tensor = torch.tensor(item_indices, dtype=torch.long)
        item_matrix = model.encode_item(item_tensor).cpu().numpy().astype(np.float32)

    for item_idx, emb in zip(item_indices, item_matrix):
        item_emb[idx_to_item[item_idx]] = emb
    return item_emb


def load_or_train_youtube_dnn(
    user_item_history: Dict[int, List[int]],
    mode_dir: Path,
    args: argparse.Namespace,
) -> Tuple["YouTubeDNNModel", Dict[int, int], Dict[int, int]]:
    model_path = mode_dir / "youtubeDNN.pt"
    vocab_path = mode_dir / "youtubeDNN_vocab.pkl"

    item_to_idx, idx_to_item = build_item_vocab(user_item_history)

    if model_path.exists() and vocab_path.exists() and not args.retrain_model:
        print(f"load youtubeDNN model from: {model_path}")
        model = YouTubeDNNModel(
            item_num=len(item_to_idx),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
        )
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        saved_vocab = load_pickle(vocab_path)
        return model, saved_vocab["item_to_idx"], saved_vocab["idx_to_item"]

    train_samples = build_train_samples(
        user_item_history=user_item_history,
        item_to_idx=item_to_idx,
        max_seq_len=args.max_seq_len,
    )
    print(f"youtubeDNN train sample num: {len(train_samples)}")
    model = train_model(train_samples=train_samples, item_num=len(item_to_idx), args=args)
    torch.save(model.state_dict(), model_path)
    save_pickle({"item_to_idx": item_to_idx, "idx_to_item": idx_to_item}, vocab_path)
    print(f"save youtubeDNN model to: {model_path}")
    print(f"save youtubeDNN vocab to: {vocab_path}")
    return model, item_to_idx, idx_to_item


def build_faiss_index(item_emb: Dict[int, np.ndarray]) -> Tuple[faiss.IndexFlatIP, List[int]]:
    item_ids = list(item_emb.keys())
    emb_matrix = np.vstack([item_emb[item_id] for item_id in item_ids]).astype(np.float32)
    faiss.normalize_L2(emb_matrix)

    # 这里用内积索引，但因为向量先做过 L2 归一化，所以等价于 cosine 相似度检索。
    index = faiss.IndexFlatIP(emb_matrix.shape[1])
    index.add(emb_matrix)
    return index, item_ids


def build_user_embeddings(
    model: "YouTubeDNNModel",
    query_users: List[int],
    user_item_history: Dict[int, List[int]],
    item_to_idx: Dict[int, int],
    max_seq_len: int,
    embed_dim: int,
) -> Tuple[List[int], List[List[int]], np.ndarray]:
    model.eval()
    kept_users = []
    kept_item_lists = []
    seq_list = []

    for user_id in query_users:
        item_list = user_item_history.get(user_id, [])
        if not item_list:
            continue
        seq = pad_sequence(item_list, item_to_idx=item_to_idx, max_seq_len=max_seq_len)
        if max(seq) == 0:
            continue
        kept_users.append(user_id)
        kept_item_lists.append(item_list)
        seq_list.append(seq)

    if not seq_list:
        return [], [], np.empty((0, embed_dim), dtype=np.float32)

    with torch.no_grad():
        seq_tensor = torch.tensor(seq_list, dtype=torch.long)
        user_emb = model.encode_user(seq_tensor).cpu().numpy().astype(np.float32)
    return kept_users, kept_item_lists, user_emb


def build_recall_result(
    query: pd.DataFrame,
    user_item_history: Dict[int, List[int]],
    model: "YouTubeDNNModel",
    item_to_idx: Dict[int, int],
    idx_to_item: Dict[int, int],
    recall_item_num: int,
    faiss_search_topk: int,
    faiss_batch_size: int,
    max_seq_len: int,
    embed_dim: int,
) -> pd.DataFrame:
    item_emb = build_item_embeddings(model, idx_to_item)
    index, item_ids = build_faiss_index(item_emb)

    rows = []
    query_users = query[USER_COL].drop_duplicates().tolist()
    search_topk = max(faiss_search_topk, recall_item_num)

    kept_users, kept_item_lists, user_emb = build_user_embeddings(
        model=model,
        query_users=query_users,
        user_item_history=user_item_history,
        item_to_idx=item_to_idx,
        max_seq_len=max_seq_len,
        embed_dim=embed_dim,
    )
    if len(kept_users) == 0:
        return pd.DataFrame(columns=[USER_COL, ITEM_COL, SCORE_COL, RANK_COL])

    for start in tqdm(range(0, len(kept_users), faiss_batch_size), desc="recalling youtubeDNN"):
        end = start + faiss_batch_size
        batch_users = kept_users[start:end]
        batch_item_lists = kept_item_lists[start:end]
        batch_emb = user_emb[start:end].copy()
        faiss.normalize_L2(batch_emb)
        sim_scores, sim_indices = index.search(batch_emb, search_topk)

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

    click, query, mode_dir = load_data(data_dir=args.data_dir, mode=args.mode)
    user_item_history = build_user_item_history(click)

    model, item_to_idx, idx_to_item = load_or_train_youtube_dnn(
        user_item_history=user_item_history,
        mode_dir=mode_dir,
        args=args,
    )

    recall_df = build_recall_result(
        query=query,
        user_item_history=user_item_history,
        model=model,
        item_to_idx=item_to_idx,
        idx_to_item=idx_to_item,
        recall_item_num=args.recall_item_num,
        faiss_search_topk=args.faiss_search_topk,
        faiss_batch_size=args.faiss_batch_size,
        max_seq_len=args.max_seq_len,
        embed_dim=args.embed_dim,
    )
    recall_df = add_recall_label(recall_df=recall_df, query_df=query)

    recall_path = mode_dir / "recall_youtubeDNN.pkl"
    recall_df.to_pickle(recall_path)

    eval_topks = parse_topks(topks=args.eval_topks, recall_item_num=args.recall_item_num)
    metrics = evaluate_recall(recall_df=recall_df, query_df=query, topks=eval_topks)
    print(f"mode: {args.mode}")
    print(f"recall shape: {recall_df.shape}")
    print(f"saved recall to: {recall_path}")
    print(metrics)


if __name__ == "__main__":
    main()

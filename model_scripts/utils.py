import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets, Dataset
from safetensors.torch import save_file, load_file
from model_scripts.HNet import HNetEmbedding
from model_scripts.configs import CACHE_DIR



def save_model_safetensors(model, path="hnet.safetensors"):
    save_file(model.state_dict(), path)
    print(f"[✓] Saved full model to {path}")


def load_model_safetensors(path, dim=256, max_dim=2048, device="cuda"):
    model = HNetEmbedding(dim=dim, max_dim=max_dim).to(device)
    state_dict = load_file(path)

    # Strip the "model." prefix if it exists
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("teacher"):
            continue
        if k.startswith("model."):
            new_state_dict[k[len("model."):]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model


def sliding_or_crop(byte_seq, max_len=2048, stride=1024, mode="random"):
    n = len(byte_seq)
    if n <= max_len:
        return byte_seq

    if mode == "sliding":
        # return the first sliding window (could randomize which one per epoch)
        num_windows = (n - max_len) // stride + 1
        window_idx = torch.randint(0, num_windows, (1,)).item()
        start = window_idx * stride
        return byte_seq[start:start + max_len]

    elif mode == "random":
        start = torch.randint(0, max(1, n - max_len + 1), (1,)).item()
        return byte_seq[start:start + max_len]
    

def collate_fn(batch, max_len=2048, mode="random"):
    """for sentence1:str sentence2:str label: float[0,1] datasets"""
    def encode(text):
        x = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
        x = sliding_or_crop(x, max_len=max_len, stride=max_len//2, mode=mode)
        return x

    a = [encode(b["sentence1"]) for b in batch]
    b = [encode(b["sentence2"]) for b in batch]

    # Pad to uniform length
    a = nn.utils.rnn.pad_sequence(a, batch_first=True, padding_value=0)
    b = nn.utils.rnn.pad_sequence(b, batch_first=True, padding_value=0)

    sims = torch.tensor([b["label"] for b in batch], dtype=torch.float)
    return a, b, sims


def get_dataloader(batch_size=16, k=None):
    ds = Dataset.load_from_disk("data/embedding_training_dataset")
    if k:
        ds = ds.shuffle(seed=42).select(range(min(k, len(ds))))

    return DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=11)


def collate_fn_teacher(batch):
    """
    batch: [{"text": str, "embedding": np.array}, ...]
    """
    # Encode to byte sequences
    byte_seqs = [torch.tensor(list(ex["text"].encode("utf-8")), dtype=torch.long) for ex in batch]

    # Pad
    x = nn.utils.rnn.pad_sequence(byte_seqs, batch_first=True, padding_value=0)

    # Teacher embeddings (float32 tensor)
    teacher_embs = torch.tensor([ex["embedding"] for ex in batch], dtype=torch.float)

    return x, teacher_embs


def get_teacher_dataloader(path="data/teacher_embeddings", batch_size=16, k=None):
    ds = Dataset.load_from_disk(path)
    if k:
        ds = ds.shuffle(seed=42).select(range(min(k, len(ds))))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_teacher, num_workers=11)


class GroupBatchSampler(Sampler):
    def __init__(self, dataset, shuffle=True):
        self.dataset = dataset
        self.shuffle = shuffle
        # map group_id -> list of indices
        self.group_to_indices = {}
        for idx, ex in enumerate(dataset):
            gid = ex["group_id"]
            self.group_to_indices.setdefault(gid, []).append(idx)
        self.group_ids = list(self.group_to_indices.keys())

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.group_ids)
        for gid in self.group_ids:
            yield self.group_to_indices[gid]

    def __len__(self):
        return len(self.group_ids)
    

def collate_fn_group(batch):
    """
    batch: all rows from a single group_id
    """
    # query (take first row, since query_text/emb are same in group)
    query_text = batch[0]["query_text"]
    q_emb = batch[0]["query_emb"]
    q_gid = batch[0]["group_id"]

    q_x = torch.tensor(list(query_text.encode("utf-8")), dtype=torch.long).unsqueeze(0)
    q_emb = torch.tensor(q_emb, dtype=torch.float).unsqueeze(0)

    # docs (all slices: 1 positive + negatives)
    docs = [ex["doc_text"] for ex in batch]
    d_embs = torch.tensor([ex["doc_emb"] for ex in batch], dtype=torch.float)
    d_labels = [ex["type"] for ex in batch]
    d_gids   = [ex["group_id"] for ex in batch]

    byte_d = [torch.tensor(list(d.encode("utf-8")), dtype=torch.long) for d in docs]
    d_x = nn.utils.rnn.pad_sequence(byte_d, batch_first=True, padding_value=0)

    return (q_x, q_emb, [q_gid]), (d_x, d_embs, d_labels, d_gids)


def get_hardneg_dataloader(path="data/teacher_embeddings_with_negs"):
    ds = Dataset.load_from_disk(path)
    batch_sampler = GroupBatchSampler(ds, shuffle=True)
    return DataLoader(
        ds,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn_group,
        num_workers=8
    )
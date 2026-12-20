import ast

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset

from ab.nn.util.Const import data_dir

HF_DATASET = "withmartian/routerbench"
HF_FILE = "routerbench_0shot.pkl"

# Prompts are encoded as UTF-8 bytes shifted by 1, so 0 is reserved for padding.
PAD_IDX = 0
MAX_PROMPT_BYTES = 2048

# Same train/test split as the RouterBench reference code (utils.build_train_eval_dataset):
# unique sample_ids of each eval_name shuffled with seed 42, first 70% for training.
TRAIN_FRACTION = 0.7
SPLIT_SEED = 42

_cache_dir = str(data_dir / "routerbench")


def loader(transform_fn, task):
    """Prompt -> best LLM (classification over the 11 routees).

    Labels come from the dataset's oracle_model_to_route_to column; prompts without any
    correct model ('no_model_correct') are dropped since they have no routing target.
    """
    df = pd.read_pickle(hf_hub_download(HF_DATASET, HF_FILE, repo_type="dataset", cache_dir=_cache_dir))

    models = [col.replace("|model_response", "") for col in df.columns if "|model_response" in col]
    model_index = {name: i for i, name in enumerate(models)}

    df = df[df["oracle_model_to_route_to"].isin(models)]
    prompts = df["prompt"].map(prompt_text).tolist()
    labels = df["oracle_model_to_route_to"].map(model_index).tolist()

    train_idx, test_idx = split_indices(df["eval_name"].to_numpy(), df["sample_id"].to_numpy())
    train_set = RouterBenchDataset([prompts[i] for i in train_idx], [labels[i] for i in train_idx], transform_fn)
    test_set = RouterBenchDataset([prompts[i] for i in test_idx], [labels[i] for i in test_idx], transform_fn)
    return (len(models),), 1.0 / len(models), train_set, test_set


def prompt_text(value):
    """Prompts are stored as a stringified list of message strings; join them with newlines."""
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value
    if isinstance(parsed, (list, tuple)) and parsed and all(isinstance(part, str) for part in parsed):
        return "\n".join(parsed)
    return value


def split_indices(eval_names, sample_ids):
    train_ids, test_ids = set(), set()
    for eval_name in np.unique(eval_names):
        ids = np.unique(sample_ids[eval_names == eval_name])
        np.random.default_rng(SPLIT_SEED).shuffle(ids)
        cut = int(len(ids) * TRAIN_FRACTION)
        train_ids.update(ids[:cut].tolist())
        test_ids.update(ids[cut:].tolist())
    train_idx = np.flatnonzero(np.isin(sample_ids, list(train_ids)))
    test_idx = np.flatnonzero(np.isin(sample_ids, list(test_ids)))
    return train_idx, test_idx


def encode_prompt(text):
    return torch.tensor([b + 1 for b in text.encode("utf-8")[:MAX_PROMPT_BYTES]], dtype=torch.long)


def collate(batch):
    inputs, labels = zip(*batch)
    if inputs[0].dim() == 1 and inputs[0].is_floating_point():
        return torch.stack(inputs), torch.stack(labels)
    encoded = torch.full((len(inputs), max(len(x) for x in inputs)), PAD_IDX, dtype=torch.long)
    for row, x in enumerate(inputs):
        encoded[row, :len(x)] = x
    return encoded, torch.stack(labels)


class RouterBenchDataset(Dataset):
    def __init__(self, prompts, labels, transform_fn=None):
        self.prompts = prompts
        self.labels = labels
        self.transform_fn = transform_fn
        self.collate_fn = collate

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        inputs = encode_prompt(self.prompts[idx])
        if self.transform_fn is not None:
            inputs = self.transform_fn(inputs)
        return inputs, torch.tensor(self.labels[idx], dtype=torch.long)

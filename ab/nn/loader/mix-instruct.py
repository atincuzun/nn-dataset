import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from ab.nn.util.Const import data_dir

HF_DATASET = "llm-blender/mix-instruct"

# Prompts are encoded as UTF-8 bytes shifted by 1, so 0 is reserved for padding.
PAD_IDX = 0
MAX_PROMPT_BYTES = 2048

# Automatic metric used to pick the best candidate response per prompt.
BEST_MODEL_METRIC = "bertscore"

_cache_dir = str(data_dir / "mix-instruct")


def loader(transform_fn, task):
    """Prompt -> best LLM (classification over the 12 candidate generators).

    The label is the candidate with the highest BERTScore, the metric used by LLM-Blender.
    Official train/test splits are used; the 5k validation split is ignored.
    """
    train_hf = load_dataset(HF_DATASET, split="train", cache_dir=_cache_dir)
    test_hf = load_dataset(HF_DATASET, split="test", cache_dir=_cache_dir)

    models, train_best = best_models(train_hf)
    test_models, test_best = best_models(test_hf)
    model_index = {name: i for i, name in enumerate(sorted(models | test_models))}
    num_models = len(model_index)

    train_set = MixInstructDataset(train_hf, [model_index[name] for name in train_best], transform_fn)
    test_set = MixInstructDataset(test_hf, [model_index[name] for name in test_best], transform_fn)
    return (num_models,), 1.0 / num_models, train_set, test_set


def best_models(hf_split):
    models = set()
    best = []
    for row in hf_split:
        candidates = row["candidates"]
        models.update(candidate["model"] for candidate in candidates)
        top = max(candidates, key=lambda candidate: candidate["scores"][BEST_MODEL_METRIC])
        best.append(top["model"])
    return models, best


def prompt_text(row):
    return "\n".join(part for part in (row["instruction"], row["input"]) if part.strip())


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


class MixInstructDataset(Dataset):
    def __init__(self, hf_split, labels, transform_fn=None):
        self.hf_split = hf_split
        self.labels = labels
        self.transform_fn = transform_fn
        self.collate_fn = collate

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        inputs = encode_prompt(prompt_text(self.hf_split[idx]))
        if self.transform_fn is not None:
            inputs = self.transform_fn(inputs)
        return inputs, torch.tensor(self.labels[idx], dtype=torch.long)

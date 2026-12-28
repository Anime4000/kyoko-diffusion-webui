"""The two SDXL tokenizers.

Both use the same BPE vocabulary but clean text differently. Known differences: HTML entities in a
prompt that also contains "<", and literal special tokens. Each encoder must use its own tokenizer.
ftfy must be installed: without it transformers cleans text another way.

The CLIP-L vocabulary is built from the BPE file inside open_clip. No Hugging Face download.
"""

from __future__ import annotations

import json
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _open_clip_tokenizer():
    from open_clip.tokenizer import SimpleTokenizer

    return SimpleTokenizer()


@lru_cache(maxsize=1)
def build_clip_l_tokenizer():
    """transformers.CLIPTokenizer equal to openai/clip-vit-large-patch14."""
    from transformers import CLIPTokenizer

    source = _open_clip_tokenizer()
    vocab = {k: v for k, v in source.encoder.items()}
    vocab["<|startoftext|>"] = vocab.pop("<start_of_text>")
    vocab["<|endoftext|>"] = vocab.pop("<end_of_text>")
    merges = sorted(source.bpe_ranks, key=source.bpe_ranks.get)

    with tempfile.TemporaryDirectory() as tmp:
        vocab_file, merges_file = Path(tmp, "vocab.json"), Path(tmp, "merges.txt")
        vocab_file.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        lines = ["#version: 0.2"] + [" ".join(m) for m in merges]
        merges_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return CLIPTokenizer(
            str(vocab_file), str(merges_file),
            unk_token="<|endoftext|>", bos_token="<|startoftext|>",
            eos_token="<|endoftext|>", pad_token="<|endoftext|>",
            model_max_length=77,
        )


class ClipLTokenizer:
    """Text encoder 1. Pads with the end token."""

    def __init__(self):
        self.tokenizer = build_clip_l_tokenizer()
        self.comma_token = self.tokenizer.get_vocab()[",</w>"]
        self.id_start = self.tokenizer.bos_token_id
        self.id_end = self.tokenizer.eos_token_id
        self.id_pad = self.id_end

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return self.tokenizer(texts, truncation=False, add_special_tokens=False, verbose=False)["input_ids"]


class ClipGTokenizer:
    """Text encoder 2 (OpenCLIP bigG). Pads with 0 after the first end token."""

    def __init__(self):
        self.tokenizer = _open_clip_tokenizer()
        self.comma_token = self.tokenizer.encoder[",</w>"]
        self.id_start = self.tokenizer.encoder["<start_of_text>"]
        self.id_end = self.tokenizer.encoder["<end_of_text>"]
        self.id_pad = 0

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return [self.tokenizer.encode(text) for text in texts]

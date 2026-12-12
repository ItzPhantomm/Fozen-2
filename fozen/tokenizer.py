"""Compact byte-level BPE tokenizer (V=512 default) for Fozen-2."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3


class FozenTokenizer:
    """Lossless byte-level BPE tokenizer backed by Rust HuggingFace tokenizers."""

    def __init__(self, tok: Tokenizer) -> None:
        self._tok = tok

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @classmethod
    def create_byte_fallback(cls, vocab_size: int = 512) -> "FozenTokenizer":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        # Seed initial byte alphabet without requiring external files
        tok.train_from_iterator(["Fozen-2 Project Infinity byte initialization."], trainer=trainer)
        return cls(tok)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 512, min_frequency: int = 2) -> "FozenTokenizer":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def train_files(cls, files: Sequence[str | Path], vocab_size: int = 512, min_frequency: int = 2) -> "FozenTokenizer":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train([str(f) for f in files], trainer=trainer)
        return cls(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [enc.ids for enc in self._tok.encode_batch(list(texts))]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        filtered = [int(i) for i in ids if not skip_special_tokens or int(i) >= len(SPECIAL_TOKENS)]
        return self._tok.decode(filtered, skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> "FozenTokenizer":
        return cls(Tokenizer.from_file(str(path)))

"""Prompt -> 77-token chunks with a weight per token.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/sd_hijack_clip.py (AGPL-3.0).
Changes: settings and embedding lookup are arguments instead of globals.
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field

from kyoko.config import EngineSettings
from kyoko.prompt.parser import parse_prompt_attention

CHUNK_LENGTH = 75

PromptChunkFix = namedtuple("PromptChunkFix", ["offset", "embedding"])
"""Textual inversion vectors go at tensor position offset + 1 (after the start token)."""


@dataclass
class PromptChunk:
    tokens: list[int] = field(default_factory=list)
    multipliers: list[float] = field(default_factory=list)
    fixes: list[PromptChunkFix] = field(default_factory=list)


def no_embeddings(tokens, position):
    return None, None


def empty_chunk(tokenizer) -> PromptChunk:
    return PromptChunk(
        tokens=[tokenizer.id_start] + [tokenizer.id_end] * (CHUNK_LENGTH + 1),
        multipliers=[1.0] * (CHUNK_LENGTH + 2),
    )


def tokenize_line(line: str, tokenizer, settings: EngineSettings, find_embedding=no_embeddings):
    """Returns (chunks, token_count).

    find_embedding(tokens, position) -> (embedding, length_in_tokens), or (None, None).
    embedding needs a `vectors` attribute: the number of tokens it fills.
    """
    if settings.emphasis != "None":
        parsed = parse_prompt_attention(line)
    else:
        parsed = [[line, 1.0]]

    tokenized = tokenizer.tokenize([text for text, _ in parsed])

    chunks: list[PromptChunk] = []
    chunk = PromptChunk()
    token_count = 0
    last_comma = -1

    def next_chunk(is_last=False):
        nonlocal token_count, last_comma, chunk

        token_count += len(chunk.tokens) if is_last else CHUNK_LENGTH

        to_add = CHUNK_LENGTH - len(chunk.tokens)
        if to_add > 0:
            chunk.tokens += [tokenizer.id_end] * to_add
            chunk.multipliers += [1.0] * to_add

        chunk.tokens = [tokenizer.id_start] + chunk.tokens + [tokenizer.id_end]
        chunk.multipliers = [1.0] + chunk.multipliers + [1.0]

        last_comma = -1
        chunks.append(chunk)
        chunk = PromptChunk()

    backtrack = settings.comma_padding_backtrack

    for tokens, (text, weight) in zip(tokenized, parsed):
        if text == "BREAK" and weight == -1:
            next_chunk()
            continue

        position = 0
        while position < len(tokens):
            token = tokens[position]

            if token == tokenizer.comma_token:
                last_comma = len(chunk.tokens)

            # Chunk is full: move the text after a nearby comma into the next chunk.
            elif (
                backtrack != 0
                and len(chunk.tokens) == CHUNK_LENGTH
                and last_comma != -1
                and len(chunk.tokens) - last_comma <= backtrack
            ):
                break_location = last_comma + 1
                reloc_tokens = chunk.tokens[break_location:]
                reloc_mults = chunk.multipliers[break_location:]
                chunk.tokens = chunk.tokens[:break_location]
                chunk.multipliers = chunk.multipliers[:break_location]
                next_chunk()
                chunk.tokens = reloc_tokens
                chunk.multipliers = reloc_mults

            if len(chunk.tokens) == CHUNK_LENGTH:
                next_chunk()

            embedding, embedding_length = find_embedding(tokens, position)
            if embedding is None:
                chunk.tokens.append(token)
                chunk.multipliers.append(weight)
                position += 1
                continue

            vectors = int(embedding.vectors)
            if len(chunk.tokens) + vectors > CHUNK_LENGTH:
                next_chunk()

            chunk.fixes.append(PromptChunkFix(len(chunk.tokens), embedding))
            chunk.tokens += [0] * vectors
            chunk.multipliers += [weight] * vectors
            position += embedding_length

    if chunk.tokens or not chunks:
        next_chunk(is_last=True)

    return chunks, token_count


def apply_padding(tokens: list[int], tokenizer) -> list[int]:
    """Tokens as the encoder sees them. bigG replaces everything after the first end token with 0."""
    if tokenizer.id_end == tokenizer.id_pad:
        return list(tokens)

    index = tokens.index(tokenizer.id_end)
    return tokens[: index + 1] + [tokenizer.id_pad] * (len(tokens) - index - 1)

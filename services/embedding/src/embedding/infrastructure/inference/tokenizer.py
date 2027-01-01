from pathlib import Path

import numpy as np
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation


class TokenizerManager:
    def __init__(
        self,
        tokenizer_path: Path,
        query_instruction: str,
        max_sequence_length: int = 32768,
    ) -> None:
        self.tokenizer_path = tokenizer_path
        self.query_instruction = query_instruction
        self.max_sequence_length = max_sequence_length

        self._tokenizer: CompiledTokenizer | None = None

    def load(self) -> None:
        tokenizer = Tokenizer.from_file(str(self.tokenizer_path))

        tokenizer.padding = Padding(
            direction="left",
            pad_id=151643,
            pad_token="<|endoftext|>",
        )
        tokenizer.truncation = Truncation(
            max_length=self.max_sequence_length,
        )

        self._tokenizer = tokenizer.compile()

    def encode(
        self,
        texts: list[str],
        input_type: str,
    ) -> dict[str, np.ndarray]:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")

        if not texts:
            raise ValueError("texts cannot be empty")

        if input_type not in {"query", "document"}:
            raise ValueError(f"Unsupported input_type: {input_type}")

        formatted_texts = self._format_texts(texts, input_type)

        encodings = self._tokenizer.encode_batch(
            formatted_texts,
            add_special_tokens=True,
        )

        input_ids = np.asarray(
            [encoding.ids for encoding in encodings],
            dtype=np.int64,
        )

        attention_mask = np.asarray(
            [encoding.attention_mask for encoding in encodings],
            dtype=np.int64,
        )
        token_counts = attention_mask.sum(axis=1)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_counts": token_counts,
        }

    def _format_texts(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[str]:
        if input_type == "document":
            return texts

        return [f"Instruct: {self.query_instruction}\nQuery: {text}" for text in texts]

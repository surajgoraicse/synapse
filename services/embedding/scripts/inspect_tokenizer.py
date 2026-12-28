import json
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

MODEL_DIR = Path("models/qwen3-embedding-0.6b")


def get_token_content(value: object) -> str | None:
    if isinstance(value, dict):
        return value.get("content")
    if isinstance(value, str):
        return value
    return None


def main() -> None:
    tokenizer_config = json.loads((MODEL_DIR / "tokenizer_config.json").read_text())
    model_config = json.loads((MODEL_DIR / "config.json").read_text())

    # Step 1: Load the editable tokenizer configuration.
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    # Step 2: Compile it so we can use encoding and vocabulary APIs.
    compiled = tokenizer.compile()

    print("Tokenizers version:", tokenizers.__version__)

    print("\n=== TOKENIZER CONFIGURATION ===")
    for key in (
        "padding_side",
        "model_max_length",
        "add_bos_token",
        "add_eos_token",
        "pad_token",
        "eos_token",
        "bos_token",
    ):
        print(f"{key}: {tokenizer_config.get(key)}")

    print("\n=== MODEL CONFIGURATION ===")
    for key in (
        "hidden_size",
        "max_position_embeddings",
        "vocab_size",
    ):
        print(f"{key}: {model_config.get(key)}")

    # Step 3: Look up special token IDs on CompiledTokenizer.
    pad_token = get_token_content(tokenizer_config.get("pad_token"))
    eos_token = get_token_content(tokenizer_config.get("eos_token"))

    print("\n=== SPECIAL TOKEN IDS ===")
    for token in (pad_token, eos_token):
        if token is not None:
            print(f"{token}: {compiled.token_to_id(token)}")

    if pad_token is None:
        raise ValueError("Padding token is missing")

    pad_token_id = compiled.token_to_id(pad_token)

    if pad_token_id is None:
        raise ValueError(f"Unknown padding token: {pad_token}")

    # Step 4: Configure LEFT padding before compiling again.
    from tokenizers import Padding

    tokenizer.padding = Padding(
        direction="left",
        pad_id=pad_token_id,
        pad_token=pad_token,
    )

    compiled = tokenizer.compile()

    # Step 5: Test individual tokenization.
    texts = [
        "PostgreSQL uses MVCC.",
        "Vector search finds semantically similar text.",
    ]

    print("\n=== INDIVIDUAL TOKENIZATION ===")

    for text in texts:
        encoding = compiled.encode(text)

        print(f"\nText: {text}")
        print("Tokens:", compiled.tokenize(text))
        print("Token IDs:", encoding.ids)
        print("Attention mask:", encoding.attention_mask)

    # Step 6: Test batch tokenization with left padding.
    print("\n=== BATCH TOKENIZATION ===")

    encodings = compiled.encode_batch(texts)

    for i, encoding in enumerate(encodings):
        print(f"\nSentence {i}")
        print("Tokens:", compiled.tokenize(texts[i]))
        print("Input IDs:", encoding.ids)
        print("Attention mask:", encoding.attention_mask)


if __name__ == "__main__":
    main()

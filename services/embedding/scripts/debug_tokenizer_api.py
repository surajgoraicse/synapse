import tokenizers
from tokenizers import Tokenizer
from pathlib import Path

MODEL_DIR = Path("models/qwen3-embedding-0.6b")

tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

print("Package version:", tokenizers.__version__)
print("Package location:", tokenizers.__file__)
print("Object type:", type(tokenizer))
print("Available methods:")

for name in (
    "compile",
    "encode",
    "encode_batch",
    "enable_padding",
    "get_vocab",
    "token_to_id",
):
    print(f"{name}: {hasattr(tokenizer, name)}")
download-model:
	@echo "Downloading model for embedding service"
	uv run hf download \
	  Qdrant/Qwen3-Embedding-0.6B-onnx \
	  onnx/model_quantized.onnx \
	  tokenizer.json \
	  tokenizer_config.json \
	  config.json \
	  --local-dir models/qwen3-embedding-0.6b

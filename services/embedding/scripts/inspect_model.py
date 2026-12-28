from pathlib import Path

import onnxruntime as ort

MODEL_PATH = Path("models/qwen3-embedding-0.6b/onnx/model_quantized.onnx")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print(f"ONNX Runtime: {ort.__version__}")
    print(f"Available providers: {ort.get_available_providers()}")
    print(f"Model size: {MODEL_PATH.stat().st_size / (1024**3):.2f} GB")

    print("\nLoading ONNX session...")

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    print("\n=== MODEL INPUTS ===")

    for model_input in session.get_inputs():
        print(
            f"Name: {model_input.name}\n"
            f"Shape: {model_input.shape}\n"
            f"Type: {model_input.type}\n"
        )

    print("\n=== MODEL OUTPUTS ===")

    for model_output in session.get_outputs():
        print(
            f"Name: {model_output.name}\n"
            f"Shape: {model_output.shape}\n"
            f"Type: {model_output.type}\n"
        )

    print("\n=== MODEL METADATA ===")
    print(session.get_modelmeta().custom_metadata_map)

    print("\nModel inspection completed.")


if __name__ == "__main__":
    main()

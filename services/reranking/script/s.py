import onnxruntime as ort

session = ort.InferenceSession(
    "/home/suraj/Desktop/projects/snapse/services/reranking/models/gte-reranker-modernbert-base/model_int8.onnx",
    providers=["CPUExecutionProvider"],
)

print("Inputs:")
for item in session.get_inputs():
    print(item.name, item.shape, item.type)

print("\nOutputs:")
for item in session.get_outputs():
    print(item.name, item.shape, item.type)

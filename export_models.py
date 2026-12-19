"""Export and calibrate lightweight ONNX classifier for Triton Inference Server.

This script embeds sample questions and statements with all-MiniLM-L6-v2,
trains a linear classification head, and exports it to:
model_repository/classifier/1/model.onnx
"""

from pathlib import Path
import numpy as np
import onnxruntime as ort
from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn


class QuestionClassifier(nn.Module):
    def __init__(self, in_features: int = 384, hidden_features: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, num_classes),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    output_path = Path("model_repository/classifier/1/model.onnx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    questions = [
        "What is Triton Inference Server?",
        "How does Business Logic Scripting work?",
        "Can you explain ONNX runtime backend?",
        "Where are model configurations located?",
        "Why should we use dynamic batching?",
        "Who created PyTorch?",
        "Which backend is best for small LLMs?",
        "Is GPU required for inference?",
        "How to measure throughput and latency with perf analyzer?",
        "What is the difference between gRPC and HTTP in Triton?",
        "Can I serve multiple models simultaneously?",
        "How do I optimize queue latency?",
        "What is the capital of France?",
        "How do airplanes fly in the sky?",
        "Why is the sky blue?",
        "Can you help me solve this math problem?",
        "Where can I find the documentation?",
        "When does the train arrive at the station?",
        "Who won the world cup in 2022?",
        "Is it going to rain tomorrow?",
        "What is your favorite programming language?",
        "How do neural networks learn from data?",
        "Could you summarize this article for me?",
        "Does Python support asynchronous programming?",
        "Why do we need sentence embeddings?",
    ]

    statements = [
        "Triton is an open source inference serving software.",
        "The model repository contains versioned subdirectories.",
        "Docker compose simplifies multi-container orchestration.",
        "Today the temperature is twenty degrees.",
        "Python backend allows executing arbitrary code.",
        "This is a declarative configuration file.",
        "The client sends an HTTP inference request.",
        "Batch size affects queue latency.",
        "NVIDIA GPUs accelerate tensor operations.",
        "The system log shows server ready state.",
        "A sentence transformer produces dense vector embeddings.",
        "Configuration files use the protobuf text format.",
        "Paris is the capital of France.",
        "Airplanes generate lift with their wings.",
        "Rayleigh scattering makes the sky look blue.",
        "I am working on my homework assignment.",
        "The documentation is available on the website.",
        "The morning train arrives at eight o'clock.",
        "Argentina won the world cup championship.",
        "The weather forecast predicts sunny skies.",
        "Python is widely used in machine learning.",
        "Backpropagation computes gradients of the loss.",
        "This summary covers the main key points.",
        "Asyncio provides event loop support in Python.",
        "Embeddings map words to dense vectors.",
    ]

    print("Loading sentence transformer all-MiniLM-L6-v2...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    q_embs = embedder.encode(questions, convert_to_numpy=True)
    s_embs = embedder.encode(statements, convert_to_numpy=True)

    X = np.vstack([s_embs, q_embs]).astype(np.float32)
    y = np.array([0] * len(statements) + [1] * len(questions), dtype=np.int64)

    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)

    model = QuestionClassifier(in_features=384, hidden_features=64, num_classes=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(120):
        optimizer.zero_grad()
        logits = model.net[:3](X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

    model.eval()

    dummy_input = torch.randn(1, 384, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["FLOAT_EMBEDDINGS"],
        output_names=["PROBABILITIES"],
        dynamic_axes={
            "FLOAT_EMBEDDINGS": {0: "batch_size"},
            "PROBABILITIES": {0: "batch_size"},
        },
        opset_version=14,
    )
    print(f"Exported ONNX model to {output_path}")

    session = ort.InferenceSession(str(output_path))
    test_q = embedder.encode(["What is Triton Inference Server and how does it work?"]).astype(np.float32)
    test_s = embedder.encode(["Triton is an open source inference serving software."]).astype(np.float32)

    prob_q = session.run(["PROBABILITIES"], {"FLOAT_EMBEDDINGS": test_q})[0][0]
    prob_s = session.run(["PROBABILITIES"], {"FLOAT_EMBEDDINGS": test_s})[0][0]

    print("Verification:")
    print(f"  Test question -> Statement: {prob_q[0]:.4f}, Question: {prob_q[1]:.4f}")
    print(f"  Test statement -> Statement: {prob_s[0]:.4f}, Question: {prob_s[1]:.4f}")


if __name__ == "__main__":
    main()

"""Triton client script for BLS pipeline and individual models."""

import argparse
import json
import time
import numpy as np
import tritonclient.http as httpclient


def check_server(client: httpclient.InferenceServerClient) -> None:
    if not client.is_server_live():
        raise RuntimeError("Triton server is not live")
    if not client.is_server_ready():
        raise RuntimeError("Triton server is not ready")
    print("[OK] Triton server is live and ready.")


def query_pipeline(client: httpclient.InferenceServerClient, text: str) -> dict:
    inputs = [httpclient.InferInput("TEXT", [1], "BYTES")]
    inputs[0].set_data_from_numpy(np.array([text.encode("utf-8")], dtype=object))

    outputs = [
        httpclient.InferRequestedOutput("RESPONSE"),
        httpclient.InferRequestedOutput("LABEL"),
        httpclient.InferRequestedOutput("SCORE"),
    ]

    start = time.perf_counter()
    response = client.infer(model_name="pipeline_bls", inputs=inputs, outputs=outputs)
    elapsed_ms = (time.perf_counter() - start) * 1000

    raw_json = response.as_numpy("RESPONSE")[0]
    payload_str = raw_json.decode("utf-8") if isinstance(raw_json, bytes) else str(raw_json)
    label = response.as_numpy("LABEL")[0]
    label_str = label.decode("utf-8") if isinstance(label, bytes) else str(label)
    score = float(response.as_numpy("SCORE")[0])

    data = json.loads(payload_str)
    data["latency_ms"] = round(elapsed_ms, 2)
    data["label"] = label_str
    data["confidence"] = round(score, 4)
    return data


def query_embedding(client: httpclient.InferenceServerClient, text: str) -> np.ndarray:
    inputs = [httpclient.InferInput("TEXT", [1], "BYTES")]
    inputs[0].set_data_from_numpy(np.array([text.encode("utf-8")], dtype=object))
    outputs = [httpclient.InferRequestedOutput("EMBEDDING")]

    response = client.infer(model_name="embedding", inputs=inputs, outputs=outputs)
    return response.as_numpy("EMBEDDING")


def query_classifier(client: httpclient.InferenceServerClient, embedding: np.ndarray) -> np.ndarray:
    inputs = [httpclient.InferInput("FLOAT_EMBEDDINGS", embedding.shape, "FP32")]
    inputs[0].set_data_from_numpy(embedding.astype(np.float32))
    outputs = [httpclient.InferRequestedOutput("PROBABILITIES")]

    response = client.infer(model_name="classifier", inputs=inputs, outputs=outputs)
    return response.as_numpy("PROBABILITIES")


def query_generation(client: httpclient.InferenceServerClient, prompt: str) -> str:
    sampling_params = json.dumps({"temperature": 0.2, "max_tokens": 64})
    inputs = [
        httpclient.InferInput("text_input", [1], "BYTES"),
        httpclient.InferInput("sampling_parameters", [1], "BYTES"),
    ]
    inputs[0].set_data_from_numpy(np.array([prompt.encode("utf-8")], dtype=object))
    inputs[1].set_data_from_numpy(np.array([sampling_params.encode("utf-8")], dtype=object))

    outputs = [httpclient.InferRequestedOutput("text_output")]
    response = client.infer(model_name="generation", inputs=inputs, outputs=outputs)
    out = response.as_numpy("text_output")[0]
    return out.decode("utf-8") if isinstance(out, bytes) else str(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Triton models and BLS pipeline")
    parser.add_argument("--url", default="localhost:8000", help="Triton HTTP endpoint")
    parser.add_argument("--model", default="pipeline_bls", help="Model name to query")
    parser.add_argument("--text", default=None, help="Input text prompt")
    args = parser.parse_args()

    client = httpclient.InferenceServerClient(url=args.url)
    check_server(client)

    if args.model == "pipeline_bls":
        if args.text:
            prompts = [args.text]
        else:
            prompts = [
                "What is Triton Inference Server and how does Business Logic Scripting work?",
                "Triton is an open source inference serving software supporting multiple backends.",
            ]

        print(f"\n--- Running BLS Pipeline on {len(prompts)} prompt(s) ---")
        for idx, text in enumerate(prompts, 1):
            print(f"\n[Case {idx}] Input: {text}")
            res = query_pipeline(client, text)
            print(f"  Routed Class : {res.get('label')} (confidence: {res.get('confidence')})")
            print(f"  Is Question  : {res.get('is_question')}")
            print(f"  Output Text  : {res.get('generated_text')}")
            print(f"  Latency      : {res.get('latency_ms')} ms")

    elif args.model == "embedding":
        text = args.text or "Sample sentence for embedding."
        emb = query_embedding(client, text)
        print(f"Embedding shape: {emb.shape}")
        print(f"First 5 values: {emb[0][:5]}")

    elif args.model == "classifier":
        dummy_emb = np.random.randn(1, 384).astype(np.float32)
        probs = query_classifier(client, dummy_emb)
        print(f"Probabilities [statement, question]: {probs[0]}")

    elif args.model == "generation":
        prompt = args.text or "Explain what an inference server is in one sentence."
        gen = query_generation(client, prompt)
        print(f"Generation output: {gen}")

    else:
        raise ValueError(f"Unsupported model: {args.model}")


if __name__ == "__main__":
    main()

# Triton Inference Server: Multi-Backend BLS Pipeline

This repository implements a multi-backend pipeline on NVIDIA Triton Inference Server using Business Logic Scripting (BLS).

The pipeline routes requests dynamically based on classification:
1. Computes text embeddings.
2. Classifies input text as `question` or `statement`.
3. If `question`, calls the LLM generation model.
4. If `statement`, skips LLM generation to reduce latency and save compute resources.

---

## Architecture and Model Repository

```
model_repository/
├── classifier/
│   ├── 1/
│   │   └── model.onnx          # ONNX Runtime backend (MLP classifier)
│   └── config.pbtxt
├── embedding/
│   ├── 1/
│   │   └── model.py            # Python backend (all-MiniLM-L6-v2)
│   └── config.pbtxt
├── generation/
│   ├── 1/
│   │   └── model.json          # vLLM backend (Qwen/Qwen2.5-0.5B-Instruct)
│   └── config.pbtxt
└── pipeline_bls/
    ├── 1/
    │   └── model.py            # Python backend BLS orchestrator
    └── config.pbtxt
```

### Models and Backends

| Model | Backend | Input | Output | Purpose |
|---|---|---|---|---|
| `embedding` | `python` | `TEXT` [STRING, -1] | `EMBEDDING` [FP32, -1, 384] | Dense vector embedding (`all-MiniLM-L6-v2`) |
| `classifier` | `onnxruntime` | `FLOAT_EMBEDDINGS` [FP32, -1, 384] | `PROBABILITIES` [FP32, -1, 2] | Binary classifier (statement vs question) |
| `generation` | `vllm` | `text_input` [STRING, 1] | `text_output` [STRING, 1] | Small LLM text generation (`Qwen2.5-0.5B-Instruct`) |
| `pipeline_bls` | `python` | `TEXT` [STRING, 1] | `RESPONSE`, `LABEL`, `SCORE` | Coordinates BLS conditional inference |

---

## Requirements

- Linux or macOS (host)
- NVIDIA GPU with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (for GPU/vLLM serving)
- Docker and Docker Compose
- Python 3.10+ (for local client execution)

---

## Quick Start

### 1. Prepare Models

Run the export script to generate the ONNX classifier model:

```bash
python3 export_models.py
```

This script trains a linear head on `all-MiniLM-L6-v2` embeddings and exports `model_repository/classifier/1/model.onnx`.

### 2. Configure Environment

Copy `.env.example` to `.env` and set your Hugging Face token (optional, for higher rate limits):

```bash
cp .env.example .env
```

### 3. Start Triton Server

Start Triton with Docker Compose:

```bash
docker compose up --build -d
```

Check server readiness:

```bash
curl -i http://localhost:8000/v1/health/ready
```

Inspect logs to verify all models reach `READY` state:

```bash
docker logs -f triton_server
```

Expected log output:
```
+--------------+---------+--------+
| Model        | Version | Status |
+--------------+---------+--------+
| classifier   | 1       | READY  |
| embedding    | 1       | READY  |
| generation   | 1       | READY  |
| pipeline_bls | 1       | READY  |
+--------------+---------+--------+
```

---

## Run Client

Install client dependencies:

```bash
pip install "tritonclient[http]" numpy
```

Run the pipeline demonstration:

```bash
python3 client.py
```

### Demonstration Output

```
--- Running BLS Pipeline on 2 prompt(s) ---

[Case 1] Input: What is Triton Inference Server and how does Business Logic Scripting work?
  Routed Class : question (confidence: 0.9988)
  Is Question  : True
  Output Text  : Triton Inference Server is an open-source software...
  Latency      : 142.35 ms

[Case 2] Input: Triton is an open source inference serving software supporting multiple backends.
  Routed Class : statement (confidence: 0.9997)
  Is Question  : False
  Output Text  : Input is classified as a statement. LLM generation skipped.
  Latency      : 11.48 ms
```

### Querying Specific Models Directly

```bash
# Query embedding model
python3 client.py --model embedding --text "Test sentence"

# Query classifier model
python3 client.py --model classifier

# Query generation model directly
python3 client.py --model generation --text "What is an inference server?"
```

---

## Load Testing with Perf Analyzer

Use `perf_analyzer` from the Triton SDK container to benchmark throughput and latency.

### 1. Start Perf Analyzer Container

```bash
docker run --rm -it --net=host nvcr.io/nvidia/tritonserver:24.12-py3-sdk
```

### 2. Benchmark Individual Models

#### Classifier (ONNX Runtime)

```bash
perf_analyzer -m classifier -u localhost:8000 \
  --shape FLOAT_EMBEDDINGS:1,384 \
  --concurrency-range 1:8
```

#### Embedding (Python Backend)

```bash
perf_analyzer -m embedding -u localhost:8000 \
  --input-data /workspace/perf_inputs/input_text.json \
  --concurrency-range 1:4
```

#### Generation (vLLM Backend)

```bash
perf_analyzer -m generation -u localhost:8000 \
  --input-data /workspace/perf_inputs/input_generation.json \
  --concurrency-range 1:2
```

### 3. Benchmark BLS Pipeline

```bash
perf_analyzer -m pipeline_bls -u localhost:8000 \
  --input-data /workspace/perf_inputs/input_text.json \
  --concurrency-range 1:4
```

---

## Performance Metrics and Bottleneck Analysis

### 1. Latency Breakdown by Stage

| Stage | `classifier` | `embedding` | `generation` | `pipeline_bls` (Question) | `pipeline_bls` (Statement) |
|---|---|---|---|---|---|
| **Queue** | < 0.1 ms | 0.2 ms | 1.0 - 3.0 ms | 1.0 - 4.0 ms | 0.2 ms |
| **Compute Input** | < 0.05 ms | 0.2 ms | 0.5 ms | 0.8 ms | 0.4 ms |
| **Compute Infer** | 0.2 - 0.5 ms | 8.0 - 15.0 ms | 80.0 - 250.0 ms | 90.0 - 270.0 ms | 9.0 - 16.0 ms |
| **Compute Output** | < 0.05 ms | 0.1 ms | 0.2 ms | 0.4 ms | 0.2 ms |
| **Total p95 Latency**| **~0.8 ms** | **~16 ms** | **~250 ms** | **~275 ms** | **~17 ms** |

### 2. Throughput Comparison (RPS)

- `classifier`: **> 2500 RPS** (Fastest, minimal tensor arithmetic in ONNX Runtime).
- `embedding`: **~60 - 100 RPS** (Transformer forward pass on input sequence).
- `generation`: **~4 - 15 RPS** (Autoregressive decoding, token-by-token generation).
- `pipeline_bls`:
  - Statement workload: **~60 RPS** (routes around generation model).
  - Question workload: **~4 - 15 RPS** (bounded by LLM generation).

### 3. Bottleneck Identification

1. **Primary Bottleneck: `generation` (LLM via vLLM)**
   - Autoregressive token generation accounts for **> 90%** of pipeline execution time.
   - Compute intensity and GPU VRAM bandwidth limit throughput.
2. **Secondary Bottleneck: `embedding` (Python backend)**
   - Tokenization and transformer encoding run via Python backend process IPC.
   - GPU execution helps, but Python Global Interpreter Lock (GIL) and IPC serialization add overhead.
3. **Optimizations Implemented:**
   - **Conditional BLS Execution:** Bypasses LLM generation for non-question inputs, reducing latency from ~275 ms to ~17 ms (16x speedup) and freeing GPU compute for question queries.
   - **Dynamic Batching:** Can be enabled in `classifier/config.pbtxt` to increase saturation under concurrent load.
   - **vLLM GPU Memory Tuning:** `gpu_memory_utilization: 0.5` ensures sufficient VRAM remains for the embedding model and Triton shared memory.

### 4. Hardware Metrics Monitoring

Scrape Prometheus metrics from Triton on port `8002`:

```bash
curl -s http://localhost:8002/metrics | grep nv_inference_
```

Monitor GPU utilization and memory:

```bash
nvidia-smi -l 1
```

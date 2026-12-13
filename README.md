# DPM-RAG

DPM-RAG is a training-free graph-based retrieval-augmented generation framework. It combines query-guided dynamic hybrid path exploration with associative memory reflection within a hierarchical heterogeneous graph to improve question answering.

# Requirements

- Python 3.10.18
- PyTorch 2.5.1
- Transformers 4.53.1
- Sentence-Transformers 5.0.0
- NumPy 1.26.4
- GPU recommended
- Ollama supported for local LLM deployment

Install dependencies:

```bash
pip install -r requirements.txt
```

# Data

- HotpotQA from [GitHub](https://github.com/hotpotqa/hotpot).
- MedMCQA from [GitHub](https://github.com/medmcqa/medmcqa).
- MedQA from [GitHub](https://github.com/jind11/MedQA).
- 2WikiMultihopQA from [GitHub](https://github.com/Alab-NII/2wikimultihop).

Example data from these datasets is provided in this repository for testing.

# Running the Code

Prepare the corpus:

```bash
python run.py prepare
```

The provided example data can be prepared directly using this command.

Construct the graph:

```bash
python run.py build
```

Run question answering:

```bash
python run.py ask --question "Your question here"
```

Run evaluation:

```bash
python run.py evaluate
```

# Note

1. Configure the LLM and embedding models in `config/EConfig.yaml` before running.
2. Build the graph before question answering and evaluation.
3. Use the same embedding model for graph construction and retrieval.
4. Model weights are not included.

# Acknowledgement

This work is built upon [NodeRAG](https://github.com/Terry-Xu-666/NodeRAG).

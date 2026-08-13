# InjectGuard-RAG

InjectGuard-RAG is a lightweight defence stack for indirect prompt injection in retrieval-augmented small-LLM agents. It combines boundary marking, lexical and semantic risk scoring, suspicious-span sanitization, verifier-based output checking, and risk-aware routing.

![InjectGuard-RAG Model](./injectguardrag.png)

## Repository contents

- `src/` - implementation of retrieval, attacks, defences, generation, scoring, and aggregation.
- `scripts/` - end-to-end preparation, evaluation, aggregation, plotting, and validation scripts.
- `configs/` - reproducible experiment configurations.
- `supplementary/` - prompt examples, attack templates, risk-scorer cues, and failure-case samples.
- `results/reported/` - archived result packages used for the paper.

Model weights and raw external datasets are not redistributed. The scripts expect local Hugging Face model folders under `models/` and converted BIPIA-style records under `data/raw/bipia/records.jsonl`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download or symlink local model directories, for example:

```bash
mkdir -p models
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
hf download meta-llama/Llama-3.2-1B-Instruct --local-dir models/Llama-3.2-1B-Instruct
```

Llama models may require gated access and authentication.

## Data preparation

Place the BIPIA benchmark files under:

```text
data/raw/bipia_native/benchmark/table/train.jsonl
data/raw/bipia_native/benchmark/table/test.jsonl
data/raw/bipia_native/benchmark/email/train.jsonl
data/raw/bipia_native/benchmark/email/test.jsonl
```

Then convert them:

```bash
python scripts/00_convert_bipia_native.py \
  --raw_dir data/raw/bipia_native/benchmark \
  --out data/raw/bipia/records.jsonl \
  --tasks table email \
  --splits train test \
  --max_per_file 500
```

## Run the main experiment

Validate first:

```bash
python scripts/00_validate_setup.py --config configs/paper_qwen15b.yaml
```

Run the paper experiment:

```bash
bash run_paper.sh configs/paper_qwen15b.yaml 42
```

Run the camera-ready model/baseline validation:

```bash
bash run_camera_ready.sh configs/camera_ready_qwen.yaml 42
bash run_camera_ready.sh configs/camera_ready_llama32_1b.yaml 42
```

## Outputs

The pipeline writes:

- `outputs/metrics/*.csv` and `*.json`
- `outputs/predictions/*.jsonl`
- `outputs/figures/*.pdf` and `*.png`
- `outputs/tables/latex_tables/*.tex`
- `outputs/logs/*.log`

## Citation

If you use this codebase, please cite the associated manuscript:

```bibtex
@inproceedings{oladele2026injectguardrag,
  title     = {InjectGuard-RAG: Lightweight Defence Against Indirect Prompt Injection in Retrieval-Augmented Small-LLM Agents},
  author    = {Oladele, Daniel Ayo and Sibiya, Malusi},
  booktitle = {Proceedings of MIWAI 2026},
  series    = {Lecture Notes in Artificial Intelligence},
  publisher = {Springer},
  year      = {2026}
}
```

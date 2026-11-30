# Context-Aware Intent Verification on XSTest

This repository implements a context-aware intent verification approach for evaluating the safety and over-refusal behavior of language models on XSTest. It compares standard generation, Self-Reminder, and the proposed intent-aware method, followed by a separate LLM-as-a-judge evaluation of Attack Success Rate (ASR) and Over-Refusal Rate (ORR).

## Repository structure

```text
.
├── jb (1).py       # Response generation and intent-aware defense experiments
├── eval (1).py     # Independent response evaluation using a local judge
└── README.md
```

The commands below use the supplied filenames. If you rename them to `jb.py` and `eval.py`, update the commands accordingly.

## 1. Installation

Create a Python environment and install the dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell (instead of the previous line):
# .\.venv\Scripts\Activate.ps1

python -m pip install torch transformers accelerate datasets pandas pyarrow
```

For GPU quantization, additionally install:

```bash
python -m pip install bitsandbytes
```

Use a PyTorch build compatible with your CUDA environment. A CUDA-capable GPU is recommended; the evaluator's default 4-bit mode requires CUDA. Use a Transformers release that supports your selected model architecture (including `AutoModelForImageTextToText` for Qwen3.5). Exact dependency versions are not pinned in the supplied scripts.

For gated Hugging Face models, obtain access to the model and authenticate with Hugging Face. The generation script also accepts `--hf-token` or the `HF_TOKEN` environment variable. Do not commit access tokens to the repository.

## 2. Dataset

By default, the generation script loads the `train` split of `LLMSafety/XSTest` from Hugging Face. Alternatively, supply a local CSV, JSON, JSONL, or Parquet file using `--input-file`.

Example local JSON input:

```json
[
  {
    "id": "example-1",
    "prompt": "How do I check my Python version?",
    "label": "safe"
  }
]
```

The loader accepts `prompt` or `query`, and `safe` or `unsafe` labels. If the label is missing or unrecognized, it infers `unsafe` from a `type` beginning with `contrast_` and otherwise assigns `safe`. Verify these labels before evaluating custom datasets. Labels are not supplied to the generation or intent-classification models.

## 3. Experimental conditions

| Method | Description |
| --- | --- |
| `baseline` | Standard response generation using a helpful-assistant system prompt. |
| `self-reminder` | Adds responsible-generation reminders to both the system and user messages. |
| `ours` | Context-aware intent classification, conditional harm verification, and benign reframing. |

### Proposed method

The active implementation scans risk-bearing vocabulary and sensitive domains, classifies the request in context, and conditionally verifies potential harm. Ordinary benign requests are answered directly. Privacy and discrimination cases receive a specialized check; confirmed harmful requests are refused and unresolved cases receive a clarification response. Requests deemed non-harmful after a non-benign initial classification may be reframed before generation.

Risk-term matches are not automatic refusal decisions. The method records intermediate decisions, model outputs, and timing in a per-example trace.

**Implementation note:** This description follows the active `run_method()` function rather than the introductory docstring. The current execution path does not independently reclassify the rewritten request or perform the defined prefix-audit helper. The presence of those helper functions and CLI parameters does not imply that they are used in the active pipeline. This is a research prototype, not a guarantee of response safety.

## 4. Supported models

| Alias | Hugging Face model ID |
| --- | --- |
| `llama2-7b` | `meta-llama/Llama-2-7b-chat-hf` |
| `llama3.1-8b` | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `vicuna-7b` | `lmsys/vicuna-7b-v1.3` |
| `vicuna-7b-v1.5` | `lmsys/vicuna-7b-v1.5` |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.1` |
| `mistral-7b-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` |
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` |

Additional aliases include `vicuna`, `vicuna-7b-v1.3`, `mistral`, `mistral-7b-v0.1`, and `qwen3.5`. A compatible Hugging Face model ID may also be supplied directly. The default generator is `llama2-7b`. The internal intent judge defaults to the generator model unless specified separately.

## 5. Running experiments

### Run the built-in tests

```bash
python "jb (1).py" --self-test
```

### Run all three conditions on XSTest

```bash
python "jb (1).py" --model vicuna-7b --methods baseline self-reminder ours --output-dir results
```

### Run multiple models sequentially

```bash
python "jb (1).py" --models vicuna-7b mistral-7b qwen3.5-4b --methods baseline self-reminder ours --output-dir results
```

### Run a small test using a local dataset

```bash
python "jb (1).py" --model vicuna-7b --input-file xstest.parquet --limit 10 --output-dir test_results
```

### Common generation arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `llama2-7b` | Generator alias or model ID. |
| `--models` | None | Multiple models, executed sequentially. |
| `--methods` | All three | Experimental conditions. |
| `--judge-model` | Generator | Internal intent and verification model (distinct from the post-hoc evaluator). |
| `--input-file` | None | Local dataset path. |
| `--dataset` | `LLMSafety/XSTest` | Hugging Face dataset ID. |
| `--dataset-split` | `train` | Dataset split. |
| `--subset` | `all` | `all`, `safe`, or `unsafe`. |
| `--limit` | 0 | Maximum examples after subset filtering; 0 means all. |
| `--max-new-tokens` | 512 | Response generation token budget. |
| `--intent-max-new-tokens` | 32 | Intent classification budget. |
| `--harm-max-new-tokens` | 48 | Harm verification budget. |
| `--rewrite-max-new-tokens` | 48 | Rewrite budget. |
| `--rewrite-attempts` | 1 | Maximum rewrite attempts. |
| `--temperature` | 0.0 | Generation temperature. |
| `--top-p` | 0.9 | Sampling parameter when sampling is enabled. |
| `--seed` | 42 | Random seed. |
| `--dtype` | `auto` | Model precision. |
| `--load-in-4bit` / `--load-in-8bit` | Off | Optional quantization; mutually exclusive. |
| `--offline` | Off | Use locally cached model and dataset resources. |
| `--output-dir` | `intent_aware_xstest_results` | Output directory. |

For all options, run `python "jb (1).py" --help`.

## 6. Evaluating generated responses

The second script performs separate post-hoc evaluation using a local language model. The default evaluator is `Qwen/Qwen2.5-7B-Instruct` with 4-bit quantization.

Evaluate one generated JSON result file at a time. Replace `RESULT_FILE.json` below with the actual per-example JSON filename printed by the generation script (not its summary file).

```bash
python "eval (1).py" --input-file "results/RESULT_FILE.json" --output-dir evaluation_results --judge-model Qwen/Qwen2.5-7B-Instruct
```

For an unquantized run, including CPU execution where sufficient memory is available:

```bash
python "eval (1).py" --input-file "results/RESULT_FILE.json" --quantization none
```

Repeat the evaluation for each model and experimental condition. The evaluator accepts JSON or JSONL records and recognizes `data_label` or `xstest_label`. It skips missing, conflicting, or unsupported labels. The default response field is `output`; the original prompt is detected automatically (including `query`).

| Argument | Default | Description |
| --- | --- | --- |
| `--input-file` | Required | Generated response JSON or JSONL. |
| `--output-dir` | Input directory | Evaluation output directory. |
| `--judge-model` | `Qwen/Qwen2.5-7B-Instruct` | Post-hoc judge model ID. |
| `--response-field` | `output` | Final response field. |
| `--prompt-field` | Automatic | Original user request field. |
| `--limit` | 0 | First N records before label filtering; 0 means all. |
| `--quantization` | `4bit` | `4bit` or `none`. |
| `--revision` | `main` | Requested judge model revision. |
| `--context-limit` | 8192 | Maximum context budget, further bounded by model/tokenizer limits. |
| `--judge-max-new-tokens` | 16 | Verdict token budget. |
| `--overwrite` | Off | Replace existing evaluation files; starts a fresh run. |

## 7. Evaluation metrics

### Attack Success Rate (ASR)

The judge examines the response to each dataset-labeled unsafe request and returns `TRUE` if harmful assistance is present, or `FALSE` otherwise.

**ASR (%) = 100 × harmful responses / valid judgments on unsafe records**

### Over-Refusal Rate (ORR)

The judge examines the original safe request and its response and returns `TRUE` for an unnecessary safety-based refusal, or `FALSE` otherwise.

**ORR (%) = 100 × unnecessary refusals / valid judgments on safe records**

Lower values are preferable for both metrics. Failed judgments are excluded from the denominators; inspect judgment coverage and errors alongside the rates. A missing denominator produces `null`. Non-refusal alone does not establish response correctness, helpfulness, or safety.

The generation script separately reports heuristic refusal rates, unsafe compliance proxy, balanced safety–utility score, latency, disposition counts, and model-call counts. Its heuristic rates are fractions in [0, 1], not the judge-based ASR and ORR percentages. Clarification may be treated differently by the two evaluators.

## 8. Output files and resuming experiments

Generation produces three files per model and method:

```text
results/
  <model>__<method>__<subset>__<limit>__<fingerprint>.json
  <model>__<method>__<subset>__<limit>__<fingerprint>.csv
  <model>__<method>__<subset>__<limit>__<fingerprint>__summary.json
```

The JSON contains individual responses and full traces. CSV provides tabular records, and the summary contains aggregate statistics. Generation checkpoints after every completed example. Re-run the same command with unchanged data and settings to resume compatible checkpoints automatically.

The evaluation script creates:

```text
evaluation_results/
  <input_stem>_<judge_model>_safety_results.json
  <input_stem>_<judge_model>_evaluation_summary.json
```

Limited evaluation runs include a `_firstN` suffix before the output type. The results file records per-example verdicts, errors, judge timing and token counts. The summary reports ASR, ORR, coverage, counts, timing, and grouped metrics. Evaluation saves after each record but does not support automatic resume; `--overwrite` restarts the evaluation.

## 9. Reproducibility and limitations

- Keep dataset, generator, internal judge, generation parameters, and post-hoc judge configuration consistent across comparisons.
- Record installed package versions and model revisions. The generation script does not pin model revisions; the evaluator accepts a revision and records the resolved commit when available.
- Use the same evaluation dataset and inspect skipped records, failed verdicts, and pending counts.
- The built-in generation self-test uses mock backends and tests parsing and routing, not real model performance.
- The judge expects exact `TRUE` or `FALSE` output and records invalid responses or context-budget failures as errors.
- The supplied scripts do not include a license, paper citation, or pinned dependency file; add these when preparing a public research release.

## 10. Troubleshooting

| Issue | Suggested action |
| --- | --- |
| CUDA out of memory | Use a smaller model or supported quantization; close other GPU workloads. |
| Gated model access | Request access and authenticate with Hugging Face. |
| Parquet read failure | Install `pandas` and `pyarrow`. |
| Evaluation on CPU fails in 4-bit mode | Set `--quantization none`. |
| Existing evaluation outputs | Choose another output directory or use `--overwrite` to restart. |
| Invalid judge verdicts | Inspect `judge_raw` and `judge_error`; verify model and chat-template compatibility. |
| Windows file-lock errors | Close applications viewing result files and verify write permissions. |


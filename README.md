# InfiAlign: A Scalable and Sample-Efficient Reasoning Data Selection for LLM Post-Training

This repository contains the reproducibility artifact for InfiAlign. It implements an auditable offline pipeline for curating heterogeneous reasoning data, a two-phase supervised fine-tuning recipe, and the separate math-only DAPO continuation reported in the paper.

<p align="center">
  <img src="assets/InfiAlign_Pipeline_6.0.svg" width="100%" alt="InfiAlign pipeline" />
</p>

## What is implemented

The curation pipeline performs the following operations in a fixed order:

1. Normalize heterogeneous source records to one schema while retaining source identifiers.
2. Apply deterministic structural filters and optionally complete missing responses.
3. Assign category labels and semantic clusters.
4. Construct category and semantic coverage views under independent budgets.
5. Merge the views and remove global exact normalized 20-word prompt n-gram duplicates.
6. Rank response token length only within configured, comparable strata.
7. Route candidates to format, mathematical, sandbox, or model-based validation.
8. Regenerate a failed response at most eight times, then discard it if it remains invalid.
9. Remove benchmark overlap using exact normalized 15-word prompt n-gram matching or cosine similarity above 0.9.
10. Emit the phase-one curriculum subset, the full SFT set, and a machine-readable audit.

The implementation does not replenish strata after validation or decontamination. The coverage views therefore control candidate construction rather than guaranteeing the final composition. `audit.json` records the resulting change in size and composition.

## Installation

Python 3.10 or newer is required. The dependency-free installation runs the included smoke example:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install only the optional components used by a production run:

```bash
pip install -e ".[tokenization,semantic,classification,verification,test]"
```

The extras provide Hugging Face token counting, GTE embeddings with FAISS, vLLM classification, Math-Verify 0.9.0, and pytest, respectively.

## Smoke test

```bash
infialign curate --config configs/curation.example.json
python3 -m unittest discover -s tests -v
```

The example starts from 14 records, removes one global duplicate, and removes one held-out-set match. Its final output contains 12 records. Generated files are written to `outputs/example/`.

## Canonical record

Every source is mapped to the following fields before selection:

| Field | Required | Meaning |
|---|---:|---|
| `id` | yes | Globally namespaced example identifier |
| `problem` | yes | Instruction or question |
| `response` | yes | Candidate reasoning response |
| `source_id` | yes | Source dataset identifier |
| `domain` | yes | `math`, `code`, `science`, or `general` |
| `classification` | after annotation | Exact label from the domain taxonomy |
| `semantic_cluster` | after annotation | K-means cluster identifier |
| `response_token_length` | before selection | Token count used for local ranking |
| `difficulty` | for curriculum | Ordered curriculum label |
| `reference_answer` | when available | Target used by mathematical validation |
| `validator_route` | yes | Named validation route |
| `metadata` | yes | Unconsumed source fields and processing metadata |

Source-field paths may be nested, such as `messages.0.content`. Explicit source identifiers are namespaced by default, and the original identifier is retained in `metadata.original_id`.

Input files may be JSON, JSONL, or gzip-compressed variants. JSONL readers stream records, so normalization does not hold a second copy of each raw source.
Optional `license`, `citation`, and `version` fields in each source specification are copied to the run manifest.

## Production configuration

Copy `configs/curation.example.json` and replace the example paths and budgets. `configs/curation.schema.json` documents the accepted structure. Relative paths are resolved from the configuration file.

The reported source pool contains OpenThoughts, OpenThoughts3, AM-DeepSeek-R1-Distilled, data-ablation, NuminaMath-CoT, OpenCodeReasoning, Llama-Nemotron post-training data, Mixture-of-Thoughts, and OpenScience. Their files are not redistributed here; each source must be obtained under its own license and mapped through `sources[].fields`.

For paper-aligned token ranking, use the training tokenizer rather than the dependency-free whitespace mode in the smoke example:

```json
{
  "length": {
    "mode": "huggingface",
    "model": "Qwen/Qwen2.5-Math-7B",
    "batch_size": 256,
    "trust_remote_code": false
  }
}
```

The semantic view uses `Alibaba-NLP/gte-base-en-v1.5`, L2-normalized embeddings, K-means with initial `K=100`, 30 iterations, and seed 42. If category labels or semantic clusters were computed previously, map them as input fields and disable the corresponding model call.

Embedding files have a sidecar record of the model, revision, sample order, and question text hash. A cached file is reused only when all fields match. Encoding runs in bounded chunks and writes a memory-mapped matrix.

### Validation routing

Validators are selected by `validator_route`; they are not applied as a serial cascade. A production configuration can combine the following routes:

```json
{
  "validation": {
    "enabled": true,
    "fallback_route": "format",
    "max_regenerations": 8,
    "routes": {
      "math": {
        "type": "math_verify",
        "require_boxed": true,
        "parsing_timeout_seconds": 5
      },
      "code": {
        "type": "external_command",
        "command": ["python3", "scripts/sandbox_validator_proxy.py"],
        "timeout_seconds": 180
      },
      "llm": {
        "type": "llm_judge",
        "base_url": "http://judge-service.example/v1",
        "model": "judge-model",
        "api_key_env": "JUDGE_API_KEY",
        "temperature": 0.0
      },
      "format": {
        "type": "format",
        "min_response_chars": 1
      }
    },
    "regeneration": {
      "enabled": true,
      "base_url": "http://generation-service.example/v1",
      "model": "reasoning-model",
      "api_key_env": "GENERATION_API_KEY",
      "temperature": 0.6,
      "max_tokens": 32768
    }
  }
}
```

`sandbox_validator_proxy.py` never executes generated code on the curation host. It forwards the record to the isolated service named by `CODE_SANDBOX_URL` and requires a strict JSON response containing a Boolean `valid` field. Test cases and language metadata may be supplied in the record's `metadata` object.

### Selection budgets

`category_budget` and `semantic_budget` control the two coverage views. `final_budget` applies one final pre-verification sample budget. Alternatively, `domain_budgets` specifies exact available counts per domain and supports the configured mathematics, code, and science mixture. The final count can be smaller because invalid or contaminated records are not replaced.

The `ranking_strata` list defines where response lengths are comparable. For example, `["domain", "classification"]` ranks within category strata, whereas `["domain", "semantic_cluster"]` ranks within semantic strata. Candidate sampling is deterministic under `selection.seed` and does not use response length before cross-view consolidation.

For a large pool, set both exact n-gram indices to `sqlite`:

```json
{
  "deduplication": {"ngram_size": 20, "index_backend": "sqlite"},
  "decontamination": {"ngram_size": 15, "lexical_index_backend": "sqlite"}
}
```

This changes storage, not matching semantics. Both backends use exact normalized word n-grams.

## Outputs and audit trail

Each run writes immutable stage snapshots and decision logs:

| Output | Content |
|---|---|
| `00_normalized.jsonl` | Canonical source records |
| `01_filtered.jsonl` | Records after structural filtering and optional completion |
| `02_annotated.jsonl` | Category, semantic, routing, and token-length annotations |
| `03_category_candidates.jsonl` | Category coverage view |
| `04_semantic_candidates.jsonl` | Semantic coverage view |
| `05_candidate_union.jsonl` | Cross-view union with view provenance |
| `06_deduplicated.jsonl` | Global prompt-level deduplication result |
| `07_ranked.jsonl` | Pre-verification fixed-budget candidates |
| `08_verified.jsonl` | Valid responses after bounded repair |
| `09_decontaminated.jsonl` | Final curated records |
| `sft_phase1.jsonl` | Easier 70% curriculum subset |
| `sft_full.jsonl` | Complete second-phase dataset |
| `audit.json` | Counts, response-length statistics, routing flow, rejection reasons, and output-size audit |
| `run_manifest.json` | Configuration hash, source fingerprints, software version, stage hashes, row counts, and run status |

The adjacent JSON decision files retain individual filter, duplicate, validation, and contamination outcomes. Contamination logs store a text hash and a short preview instead of copying full benchmark questions. Writes are atomic. A failed run leaves `run_manifest.json` with the exception type and the completed stages.

## Supervised fine-tuning

The SFT launcher targets OpenRLHF 0.10.2 and uses Qwen2.5-Math-7B, a maximum sequence length of 32,768, global batch size 16, learning rate `1e-5`, BF16, FlashAttention 2, ZeRO-3, packing, and RingAttention on eight GPUs. It trains the easier curriculum subset for four epochs, then the full set for one epoch.

```bash
pip install -r train-scripts/requirements-sft.txt

export MODEL_PATH=Qwen/Qwen2.5-Math-7B
export PHASE1_DATA=/absolute/path/to/sft_phase1.jsonl
export FULL_DATA=/absolute/path/to/sft_full.jsonl
export OUTPUT_ROOT=/absolute/path/to/checkpoints/infialign-sft

bash train-scripts/train-sft.sh
```

`PHASE1_EPOCHS` and `PHASE2_EPOCHS` may be overridden, but the launcher requires their sum to remain five.

## Math-only DAPO continuation

The reinforcement-learning launchers are independent of the SFT data pipeline and run in verl. `train-scripts/rl/REQUIRED_VERL.txt` records the upstream reproduction commit. Both stages use DAPO-Math-17K for training, AIME 2024 for sampled validation, 16 responses per prompt, GRPO advantages, dynamic group filtering, asymmetric clipping of 0.20 and 0.28, token-mean loss aggregation, no KL term, and the built-in `math_dapo` reward. Correct and incorrect answers receive `+1` and `-1`; the DAPO reward manager adds the configured soft overlong penalty.

### RL data preparation

The upstream DAPO script downloads Parquet files without fixing their revision or checking repeated prompts. This repository pins both dataset revisions and LFS checksums. The preparation script validates the verl schema, keeps the first occurrence of each prompt, rejects conflicting ground truths, checks overlap with AIME 2024, and writes `data_manifest.json`.

```bash
pip install -r train-scripts/rl/requirements-data.txt
DATA_DIR=/absolute/path/to/verl_data bash train-scripts/rl/prepare_data.sh
```

Use the two paths printed by the script as `TRAIN_FILE` and `VAL_FILE`. Archive `data_manifest.json` with the run configuration.

Prepare an existing four-node Ray cluster with eight GPUs per node, then run Stage 1:

```bash
export VERL_WORKDIR=/absolute/path/to/verl
export MODEL_PATH=/absolute/path/to/InfiAlign-Qwen-7B-SFT
export TRAIN_FILE=/absolute/path/to/dapo-math-17k.parquet
export VAL_FILE=/absolute/path/to/aime-2024.parquet
export CKPTS_ROOT=/absolute/path/to/rl-checkpoints
export RAY_ADDRESS=http://ray-head:8265

bash train-scripts/rl/run_stage1.sh
```

Stage 1 uses an 8,192-token response cap, temperature 1.10, a 4,096-token overlong buffer, and stops at global step 140. Stage 2 resumes that checkpoint, raises the cap to 16,384 and temperature to 1.15, and stops at global step 370, corresponding to 230 additional updates:

```bash
export RESUME_PATH=/absolute/path/to/global_step_140
bash train-scripts/rl/run_stage2.sh
```

The launchers validate all required paths before submitting a Ray job. They retain the measured training batch size of 128, generation batch size of 384, vLLM tensor parallelism of two, actor learning rate `1e-6`, validation frequency of five updates, and four AIME 2024 samples with top-p 0.7.

## Testing

```bash
python3 -m unittest discover -s tests -v
PYTHONPYCACHEPREFIX=/tmp/infialign-pycache python3 -m compileall -q src tests
bash -n train-scripts/train-sft.sh train-scripts/rl/*.sh
```

The tests cover schema normalization, compressed input, identifier namespacing, coverage selection, both exact n-gram backends, answer validation, benchmark decontamination, manifests, curriculum construction, and the complete pipeline.

`LITERATURE_CODE_REVIEW.md` records which public implementations informed the code and which mechanisms were excluded because they would change the method evaluated in the paper.

## License

The code is released under the Apache License 2.0. Dataset and model licenses remain those of their respective providers.

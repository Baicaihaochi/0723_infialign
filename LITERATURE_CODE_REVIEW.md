# Review of public data-curation code

Reviewed on 2026-07-20. Commit hashes are included because several repositories change their data formats over time.

## Findings

| Work | Code inspected | Relevant mechanism | Decision |
|---|---|---|---|
| [DEITA](https://github.com/hkust-nlp/deita), `b279f2c` | `selection/filter/base.py`, `combined_filter.py` | Product of quality and complexity scores, followed by greedy cosine-similarity filtering in chunks | Not used. It would add learned scores and change the selection rule evaluated in the paper. |
| [CaR](https://github.com/IronBeliever/CaR), `3357044` | `Clustering/cluster.py` | Sentence embeddings, PCA, K-means, a global quality top set, and one item from each cluster | Not used. The script has fixed budgets and a learned quality score. The cluster-coverage idea is already represented by InfiAlign's semantic view. |
| [OpenThoughts](https://github.com/open-thoughts/open-thoughts), `e86cf2d` | `deduplicate.py`, `decontaminate.py`, `open_thoughts_3/engine` | Early releases use all-pairs fuzzy matching. OpenThoughts3 processes shards and materializes operator outputs. | Fuzzy matching was rejected because it changes the stated exact n-gram rule. Sharded execution motivated the disk-backed exact index and bounded embedding batches. |
| [SemDeDup](https://github.com/facebookresearch/SemDeDup), `6b41945` | embedding, clustering, and cluster-sorting scripts | Memory-mapped embeddings and per-cluster processing | The memory-mapped embedding layout was adopted. Semantic duplicate removal was not, because the paper specifies prompt n-gram deduplication. |
| [AutoSelection](https://github.com/w253/AutoSelection), `28be1ff` | canonical loader, operators, recipe executor, traces | Canonical records, per-step counts, manifests, and executable data recipes | Canonical records and stage traces were already present. The revised code adds configuration hashes, source fingerprints, stage hashes, and failed-run status. Recipe search was not added. |
| [InsTag](https://github.com/OFA-Sys/InsTag), `aac2f27` | repository and model documentation | Open-set semantic and intent tags for measuring diversity and complexity | Not used. The repository snapshot contains no processing implementation, and replacing the fixed taxonomy with open tags would require new experiments. |
| [LESS](https://github.com/princeton-nlp/LESS), `8abf962` | gradient collection and matching scripts | Resumable gradient shards and target-conditioned influence selection | Not used. It requires warm-up training, gradient features, and a target validation set. This is a different selection objective. |
| [NaturalThoughts](https://arxiv.org/abs/2507.01921) | paper; no official processing repository was located | HDBSCAN groups, reasoning-strategy labels, and length-biased downsampling | Not used. Each item would alter the method and needs an ablation. |
| [verl DAPO recipe](https://github.com/verl-project/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo), `4f80e46` | `prepare_dapo_data.sh` and the DAPO trainer entry point | Direct download of DAPO-Math-17K and AIME24 Parquet files | The local script pins dataset revisions and checksums, validates the verl schema, removes repeated prompts in source order, rejects conflicting answers, and checks train-validation overlap. |

No source file from these repositories was copied. The changes implement the useful engineering properties against the local schema and the method stated in the paper.

## Changes made

- `iter_records` streams JSONL and supports `.jsonl.gz`; normalization no longer creates a second raw-data list.
- `save_records` writes JSONL generators directly and computes the output hash during the write.
- `run_manifest.json` records the configuration hash, source files, source row counts, runtime version, stage hashes, row counts, completion time, and failure state.
- Audit summaries are computed when a stage is written. The pipeline no longer retains every stage dataset until the end.
- The exact word n-gram index has in-memory and SQLite backends. SQLite bounds RAM without replacing exact matching with MinHash or fuzzy similarity.
- Semantic embeddings are encoded in chunks into a memory-mapped array. Cache reuse requires the same model revision, record order, identifiers, and question text.
- Contamination records contain the benchmark row index, SHA-256, and a short preview rather than the full benchmark question.
- `train-scripts/rl/prepare_data.sh` pins DAPO and AIME24 files. `prepare_data.py` writes the deduplicated verl files and `data_manifest.json`.

## Deliberately excluded changes

The code does not add DEITA scores, CaR scores, InsTag complexity, LESS influence, HDBSCAN, MinHash, or fuzzy deduplication. These are plausible baselines or future ablations, but none is an implementation detail of the current method. Adding them to the released default pipeline would make the code and paper disagree.

## Remaining scale limit

Normalization and exact matching now have bounded-input-memory paths. Balanced selection and K-means still require a global candidate view. For pools much larger than the reported experiment, an Arrow-backed record table or distributed selection pass would be preferable. That change is not included because it would add a second execution engine without improving reproducibility of the reported run.

## Fixed data versions

The RL download script fixes the following Hugging Face revisions and LFS objects:

| Dataset | Revision | File SHA-256 |
|---|---|---|
| `BytedTsinghua-SIA/DAPO-Math-17k` | `65877096c24ffa7abc4e4fa5edb95cf3413a5674` | `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941` |
| `BytedTsinghua-SIA/AIME-2024` | `aa49075e24ad594b79fdf0bdcefa735c2181be67` | `12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7` |

The generated `data_manifest.json` is the record of the actual input and output row counts. It should be archived with the W&B configuration for each run.

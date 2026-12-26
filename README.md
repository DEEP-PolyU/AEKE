# AEKE · Attributed Error-aware Knowledge Embedding

[Download AEKE.zip](https://github.com/DEEP-PolyU/AEKE/releases/download/project-v1/AEKE.zip) · [Project tutorial](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html#method-aeke) · [Data guide](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#aeke) · [Paper](https://www4.comp.polyu.edu.hk/~xiaohuang/docs/2024TKDE_Qinggang.pdf)

Train embeddings for a knowledge graph with or without entity attributes, evaluate filtered entity prediction, and rank potentially erroneous triples by confidence. This is a local research baseline for [Integrating Entity Attributes for Error-Aware Knowledge Graph Embedding](https://www4.comp.polyu.edu.hk/~xiaohuang/docs/2024TKDE_Qinggang.pdf) by Qinggang Zhang, Junnan Dong, Qiaoyu Tan and Xiao Huang, IEEE TKDE, 2024.

## Quick start

Run commands in the extracted `AEKE/` directory using CPython 3.14. A CPU is sufficient for the offline check. The training and evaluation programs also accept `--device cuda` with a compatible PyTorch build.

All six packages can share one Python 3.14 environment. If you installed the [shared requirements](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/requirements.txt), activate that environment and run `python smoke_test.py` here. To install this package alone, follow the steps below.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

On Windows use `py -3.14 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. The smoke test trains on synthetic data, checks all three attribute modes, rejects bad inputs, reloads older checkpoints and compares the error and link rankings with direct calculations. It requires no network after installation.

## Choose an attribute mode

Use the same entry points for both models. `--attribute-mode` accepts the following values.

| Option | Training behaviour |
|---|---|
| `auto` (default) | Use attributes when present. Use AEKE(none) if no default file exists and no path was supplied. |
| `required` | Train full AEKE. At least one training entity must have a matching attribute. Entities with missing attributes use a masked pool. |
| `none` | Train AEKE(none) using triples alone. Ignore attribute files, including any explicit path. |

For Python callers, `KGData(directory)` defaults to `auto`. Existing calls with `strict_attributes=True` still require attributes. An explicit `attribute_mode` takes precedence over that legacy flag.

In `auto` and `required`, a missing explicit path, an unreadable, malformed or empty file, or zero matching training entities stops the run. Check the filename, format and ID mapping. The loader reports the selected model and training coverage. To train directly on a directory containing only `train.txt` and `test.txt`, run

```sh
python -m data.check_dataset data/mykg
python -m src.train --data data/mykg --output runs/mykg --attribute-mode auto --epochs 2
python -m src.evaluate --data data/mykg --checkpoint runs/mykg/last.pt
python -m src.detect --data data/mykg --checkpoint runs/mykg/last.pt --input data/mykg/train.txt --output runs/mykg/ranked.tsv
```

During evaluation and error detection, `auto` restores the saved mode. A conflicting explicit mode fails. Supply `--attribute-file` again when using a custom filename. New attributed checkpoints verify the entity-to-attribute assignments as well as the vocabularies. Reordering rows or repeating an identical pair is harmless. Older checkpoints without the assignment checksum still load with vocabulary checks. Checkpoints predating mode selection require attributes.

## Data

Use the [project data page](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#aeke) for sources and terms. Place downloaded files in `../datasets/` alongside the extracted code directory. The source ZIP contains no benchmark data or pretrained weights.

| Dataset | Files for full AEKE |
| --- | --- |
| FB15K-237 | Original `FB15K-237.2.zip` and `FB15K_NumericalTriples.txt` |
| DB15K | `DB15K_EntityTriples.txt` and `DB15K_NumericalTriples.txt` |
| YAGO15K | `YAGO15K_EntityTriples.txt` and `YAGO15K_NumericalTriples.txt` |

For `none`, you only need the first file in each row. The downloader fetches both files by default. Pass `--attribute-mode none` to `data.download_datasets` and `data.prepare` to skip numerical attribute files. When preparing local files, `auto` checks the available inputs without downloading data. The MMKB text files may also be inside `MMKB-AEKE.zip` or the original dataset subfolders. The preparation command verifies SHA-256 checksums. As an alternative, the optional downloader fetches only the requested dataset from [Microsoft](https://www.microsoft.com/en-us/download/details.aspx?id=52312) and the [pinned MMKB release](https://github.com/mniepert/mmkb/tree/dc1c89cac110ddbb9944d6ed5ab2b3c2339d320c). Review those terms before downloading. To fetch FB15K-237 locally, run `python -m data.download_datasets FB15K-237 --raw ../datasets`.

```sh
python -m data.prepare FB15K-237 --raw ../datasets --output data/fb05 --noise 0.05 --seed 42
python -m data.check_dataset data/fb05
```

Replace the dataset name with `DB15K` or `YAGO15K` and choose a new output directory for another run. FB15K-237 retains Microsoft's splits. For DB15K and YAGO15K the script deduplicates positive triples and constructs seeded 80/10/10 splits with all entities and relations present during training. It uses attribute types from aligned numerical triples, ignoring literal values. Entities without attributes use a masked pool.

Optional `--noise 0.05` or `--noise 0.15` makes the given fraction of the final training set synthetic errors. Each replacement entity occurs in the same position for the same relation in training. All known positives and duplicate corruptions are excluded. The injected triples are saved to `injected.txt` for offline evaluation only. The default `--noise 0` leaves the graph clean and creates no such file. These seeded splits and errors are reconstructions. The exact paper splits, injected samples and results are not supplied.

## Train, evaluate and rank

The short run below exercises all three commands. Increase epochs and tune on validation data for research comparisons. Use a fresh output directory for each run.

```sh
python -m src.train --data data/fb05 --output runs/fb05 --epochs 2 --dim 128 --batch-size 512 --seed 42
python -m src.evaluate --data data/fb05 --checkpoint runs/fb05/best.pt --split test --injected data/fb05/injected.txt
python -m src.detect --data data/fb05 --checkpoint runs/fb05/best.pt --input data/fb05/train.txt --injected data/fb05/injected.txt --output runs/fb05/ranked.tsv
```

To check both models on exactly the same graph, prepare the directory once with attributes. Train twice with different output directories, keeping the split, injected errors and training budget fixed. These are short functional runs.

```sh
python -m src.train --data data/fb05 --attribute-mode required --output runs/with-attributes --epochs 2 --dim 100 --batch-size 256 --lr 0.01 --seed 42
python -m src.train --data data/fb05 --attribute-mode none --output runs/triples-only --epochs 2 --dim 100 --batch-size 256 --lr 0.01 --seed 42
```

For each run, evaluate `last.pt` with the same `injected.txt` and a separate ranking output. For clean data omit both `--injected` arguments. Run each module with `--help` for options.

- `src.train` trains the selected encoder and confidence-weighted TransE objective. The embedding dimension must be positive and even. `best.pt` tracks the minimum mean training loss. `last.pt` holds the final epoch. Both contain weights, settings, vocabularies, the requested `attribute_mode` and the effective `resolved_attribute_mode`. Restore them with matching data and vocabularies.
- `src.evaluate` prints JSON metrics for filtered head and tail prediction. It uses optimistic ties and filters all observed splits. Providing `--injected` keeps simulated training errors in the candidate pool.
- `src.detect` writes a TSV ordered from least to most confident. LT, GT and AT denote local plausibility, local/global consistency and structural/attribute agreement. The TSV keeps the AT column empty for AEKE(none). With `--injected`, it reports precision and recall at the top 1–5% of the ranking. The candidate input must then contain distinct rows and all injected errors.

## Local file contract

The default attribute filenames in lookup order are `entity_attributes.txt`, `attribute_triples.txt`, `attr_triples.txt`, `attr.txt`, `attributes.txt`, `attribute.txt` and `attributes.tsv`. Only the first existing file is selected. An ambiguous token that names one entity and maps to a different entity's numeric ID is rejected. Give numeric names an unambiguous prefix in the mapping and any name-based input files.

Use UTF-8 and identifiers without spaces.

| File | Fields per line |
|---|---|
| `train.txt`, `test.txt` and optional `valid.txt` | Head, relation, tail, separated by whitespace |
| `entity_attributes.txt` | Entity and attribute type. Any following value is ignored. |
| OpenKE `train2id.txt`, `test2id.txt` and optional `valid2id.txt` | Head ID, tail ID, relation ID. An initial count is optional. |
| `entity2id.txt`, `relation2id.txt` | Name, integer ID |
| `entities.dict`, `relations.dict` | Integer ID, name |

`--attribute-file` accepts an absolute path or a path relative to the dataset directory. If you supply ID mappings, OpenKE triples must use IDs from those mappings. A numeric name cannot stand in for an unknown ID.

## Provenance and implementation notes

This [project edition](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html#method-aeke) adapts the original AEKE implementation by Qinggang Zhang and co-authors (commit `c8538cf`). Please cite the paper above and the datasets used. No new license is granted for upstream materials.

[Section 4.4.1 and Table 4](https://www4.comp.polyu.edu.hk/~xiaohuang/docs/2024TKDE_Qinggang.pdf#page=11) describe removing the attribute view. In this implementation, AEKE(none) skips the attribute encoder, its graph attention, the structure/attribute loss and AT. Confidence is `sigmoid(LT + lambda1 * GT)`. We average the active contrastive terms, so only the local/global term contributes in `none`. The paper does not specify rescaling for this ablation. Setting `--lambda2 0` alone still trains the attribute view in full AEKE.

The full implementation uses a BiLSTM with mean pooling, a relation-conditioned attribute encoder, one attention layer per view and symmetric in-batch contrastive losses. Training builds shared-entity neighborhoods within each mini-batch. Error ranking builds neighborhoods across the whole input, caching two local feature matrices on CPU. `--max-neighbors` caps incoming sources per entity. By default the local confidence decreases with translation distance. `--lt-mode paper` selects the sign printed in Equation 15.

This release adds verified data preparation, seeded error injection, bounded-memory ranking, vectorized filtered evaluation and vocabulary-checked checkpoint loading. It fixes relative attribute paths, duplicate names in numeric mappings, high-degree neighborhoods and partial-batch weighting. Training negatives exclude observed training facts only. An optional `--confidence-gate` multiplies incoming training attention by previous-epoch triple confidences before normalization. It is an experimental extension and is off by default. Report the seed, split construction, noise fraction and command flags with results.

## Verification

The trainer uses a separate seeded generator for the batch order. This keeps batches aligned between `required` and `none` across epochs, even though the two models consume different numbers of random draws. Retraining can therefore yield different weights from earlier releases using a shared random stream. The offline check covers batch order, ambiguous IDs, and changes in attribute assignments. The benchmark checks below describe the earlier release.

Both modes completed two CPU epochs on the same FB15K-237 split with 5% injected errors, followed by filtered entity prediction and confidence ranking of all 286,437 training triples. The comparison used seed 42, dimension 100, batch size 256 and learning rate 0.01. These runs check execution only. They do not reproduce the paper's trained models or establish a performance difference.

The CPU pipeline was exercised on macOS arm64 with CPython 3.14, PyTorch 2.15.0 and NumPy 2.5.5. Each dataset completed one epoch at dimension 16 and batch size 512 with seed 42, followed by filtered test evaluation and ranking of the entire training graph. The error fractions were 5% for FB15K-237 and YAGO15K, and 15% for DB15K. These short runs check functionality only. CUDA performance and full paper replication remain unverified.

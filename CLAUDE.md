# CLAUDE.md

Your highest and best use is to challenge my thinking and force me to clarify my intent.
Plans go to `./plan.md`; all reasoning (tradeoffs, rejected alternatives, constraints) must precede implementation steps so DESIGN.md readers can reconstruct the *why* — can be one Background section or multiple purpose-named sections

## Project Overview

**ReID-HOTA** (`reid_hota` on PyPI) is a Python library for evaluating multi-object tracking and re-identification (ReID) performance. It computes both HOTA (Higher Order Tracking Accuracy) and IDF1 concurrently, with modifications to handle identity switches and re-appearances typical in ReID benchmarks.

### Architecture

Input is two `dict[str, pd.DataFrame]` (reference and comparison), keyed by video name. `HOTAReIDEvaluator.evaluate()` (`reid_hota.py:73`) runs a four-stage pipeline (full rationale, including the `__iadd__`/`_finalize()` aggregation contract and duplicate-id handling, lives in `src/reid_hota/DESIGN.md` — read it before changing pipeline internals):
1. **Cost matrices** — per-frame pairwise similarity between reference and comparison IDs (`hota_utils.py:compute_cost_per_video_per_frame`, using primitives from `similarity.py`)
2. **Jaccard merging** — per-video or global ID alignment via structural Jaccard aggregation of per-frame costs (`jaccard.py:jaccard_cost_matrices`); skipped entirely for `per_frame` alignment
3. **Hungarian assignment** — optimal GT→tracker ID mapping from the merged matrix (`cost_matrix.py:construct_assignment`, via `scipy.optimize.linear_sum_assignment`)
4. **HOTAData objects + aggregation** — `build_HOTA_objects` constructs one `HOTAData` per (video, frame); `merge_hota_data` folds per-frame results into per-video and global metrics via `__iadd__`, then calls `_finalize()` once

Parallelism via `multiprocessing.Pool`; `n_workers` controls pool size. Multiprocessing start method must be `'spawn'` (enforced in `tests/conftest.py`; important for macOS/Linux consistency).

### Key Modules (`src/reid_hota/`)

| File | Purpose |
|---|---|
| `reid_hota.py` | `HOTAReIDEvaluator` — public API, orchestrates the pipeline |
| `config.py` | `HOTAConfig` dataclass — all tunable parameters |
| `hota_data.py` | `HOTAData` — metric storage and computation; `__iadd__`/`_finalize()` enable O(N) aggregation |
| `hota_utils.py` | Orchestration glue between stages 1, 3, 4 (per-frame similarity, in-frame duplicate-comp dedup, HOTA object construction, merging); re-exports symbols from `similarity.py`/`jaccard.py` for backward compat |
| `similarity.py` | Pure similarity math: `calculate_box_ious`, `calculate_latlon_l2`, `calculate_latlonalt_l2` (ECEF reprojection via `pyproj`) |
| `jaccard.py` | Stage-2 structural Jaccard aggregation of per-frame cost matrices across frames/videos |
| `cost_matrix.py` | `CostMatrixData` sparse cost matrix; wraps Hungarian solver |
| `sparse_matrix.py` | `Sparse2DMatrix` / `Sparse1DMatrix` — dict-backed sparse arrays used internally |
| `hota_errors.py` | Custom exception hierarchy (`HOTAConfigError`, `HOTARuntimeError`, subtypes) |
| `constants.py` | Column name string constants for DataFrames (`AnnotationColumn`, `BOX_FORMAT`) |

### Similarity Metrics

- `'iou'` (default) — Intersection over Union on xyxy bounding boxes
- `'latlon'` — L2 in ECEF meters (WGS84 reprojection via `pyproj`), alt=0 assumed
- `'latlonalt'` — L2 in ECEF meters including altitude

Lat/lon similarity uses `exp(-distance / ECEF_L2_DECAY_METERS)` (default decay = 10.0 m).

### ID Alignment Methods

`HOTAConfig(id_alignment_method=...)`:
- `'global'` — single GT→tracker assignment across all videos (default; best for true ReID)
- `'per_video'` — independent assignment per video
- `'per_frame'` — independent assignment per frame (equivalent to standard MOT HOTA)

### Non-Dense Annotation Handling

`reference_contains_dense_annotations=False` (default): comparison IDs with no GT match are removed from FP counts and counted separately as `UnmatchedFP`. Useful when GT only annotates a subset of objects in the scene.

### Required DataFrame Columns

Minimum: `['frame', 'id', 'x1', 'y1', 'x2', 'y2', 'object_type']`
Geographic: add `['lat', 'lon']` (latlon) or `['lat', 'lon', 'alt']` (latlonalt)
Hash tracking: add `['box_hash']` when `track_fp_fn_tp_box_hashes=True`

### Output

All metric fields (`HOTA`, `AssA`, `DetA`, `IDF1`, `LocA`, etc.) are numpy arrays of length `len(iou_thresholds)`. Results available via `get_global_hota_data()`, `get_per_video_hota_data()`, `get_per_frame_hota_data()`, or exported to parquet/CSV via `export_to_file()`.

### Testing & Linting

```bash
uv sync                                        # install deps into .venv
uv run pytest tests/                           # full suite
uv run pytest tests/test_meva_reid_short.py    # single file
uv run pytest tests/test_meva_reid_short.py -k test_name  # single test
uv run ruff check src/ tests/                  # lint (same as CI)
```

CI (`.github/workflows/ci.yml`) runs `ruff check` then `pytest` on every push/PR to `main`; both must pass.

Tests in `tests/test_meva_reid_short.py` validate against ground-truth JSON baselines in `tests/data/meva_rid_short/` (one per `id_alignment_method`, tolerance 1e-4). `tests/conftest.py` provides `make_df` (synthetic DataFrame factory) and forces the `'spawn'` multiprocessing start method session-wide — don't bypass it when writing new tests.

### Publishing

```bash
uv build
uv publish
```

Version is set in `src/reid_hota/__init__.py`; `pyproject.toml` reads it dynamically.

## Development Setup

See [README.md](README.md) for detailed installation and configuration instructions.


## Coding Conventions

- Use `uv` for dependency management, not pip directly; with a local `.venv`
- Include code comments as needed to improve understandability for future readers (human or AI). Module docstrings for every file explaining purpose and key abstractions. Section-separator comments for logical blocks within longer files. Inline comments for non-obvious decisions, hidden constraints, or connections to other modules. Do not over-comment obvious code — this is Python, not assembly.

## Documentation Conventions

- **Per-folder READMEs:** Directories with 3+ files or non-trivial complexity have a `README.md` explaining purpose, key files, and how they connect.
- **Code-adjacent DESIGN.md:** Retrospective design docs live next to the code (e.g., `pipeline/DESIGN.md`), not in `docs/`. They capture the *why* behind architectural decisions and rejected alternatives.
- **Breadcrumbs:** When information is hard to find, add a brief summary with a link to the full details in the most logical location. See `memory/feedback_breadcrumbs.md`.

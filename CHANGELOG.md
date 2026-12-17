# Changelog

## [0.4.0] - 2026-12-16

### Fixed

Six correctness bugs found during a targeted review, each with a regression
test (see `tests/test_assignment.py`, `tests/test_gids_filtering.py`,
`tests/test_evaluator_state.py`, `tests/test_video_key_handling.py`; bug IDs
B9–B14 continue the numbering from a prior, since-resolved `B1`–`B8` review
referenced in code comments):

- **Global/per-video ID alignment could match a reference id to an unrelated
  comparison id at zero similarity** (B9). `linear_sum_assignment` always
  returns a complete matching; when a reference id had no real match, it
  could still be paired with an arbitrary, unrelated comparison id (e.g. an
  unannotated-but-real detection), with the specific pairing decided by
  label/index tie-breaking rather than the data. This could cause legitimate,
  intentionally-unannotated detections to be scored as `FP` instead of
  `UnmatchedFP`, directly penalizing results for non-dense ground truth.
  `construct_assignment()` now drops zero-similarity pairs for the
  structural (global/per-video) alignment stage. Per-frame alignment is
  unaffected — `iou_threshold=0` still accepts any genuine overlap.
- **`HOTAConfig.gids` filtering dropped comparison boxes instead of counting
  them as FP** (B10). A comparison id matched to a reference id outside
  `gids` vanished from the frame entirely instead of falling through to the
  normal FP/UnmatchedFP accounting.
- **`HOTAConfig.gids` filtering could leak unmatched reference ids through as
  false negatives** (B14). An unmatched reference id outside `gids` was not
  excluded, contrary to `gids`'s "all other IDs are ignored" contract.
- **`evaluate()` mutated the caller's input DataFrames in place** (B11).
  Missing-video backfills and column projection were written directly into
  the caller's `ref_dfs`/`comp_dfs` dicts.
- **Result getters returned live references into internal state** (B12).
  `get_global_hota_data()` / `get_per_video_hota_data()` /
  `get_per_frame_hota_data()` returned numpy arrays that aliased the
  evaluator's internal metrics; mutating a result could corrupt later calls.
- **`compute_cost_per_video_per_frame` mishandled asymmetric ref/comp video
  keys** (B13). A video present only in `comp_dfs` was silently dropped
  instead of being scored as all-FP; a video present only in `ref_dfs`
  raised `KeyError`. It now processes the full key union.

### Added

- `tests/test_assignment.py`, `tests/test_gids_filtering.py`,
  `tests/test_evaluator_state.py`, `tests/test_video_key_handling.py` —
  regression coverage for the fixes above.

## [0.3.6] - 2026-05-19

### Fixed

- Fixed handling of empty ReID HOTA data frames (`7f45019`).

### Changed

- Expanded test suite coverage (`e7ce397`).
- Test cleanup (`8e63d14`).
- Refactored `hota_utils.py`, splitting pure math into new `similarity.py`
  (IoU, ECEF L2) and `jaccard.py` (stage-2 Jaccard aggregation) modules;
  added ruff linting and a CI workflow (`2ac2cee`).

## [0.3.5] - 2026-05-04

### Changed

- Geographic (`latlon`/`latlonalt`) similarity now reprojects coordinates to
  ECEF meters using WGS84 (via `pyproj`) before computing L2 distance,
  instead of comparing raw lat/lon degrees directly (`41abbf6`).

## [0.3.4] - 2026-03-31

### Fixed

- Fixed multiple crash-level bugs; removed dead code (`823c5b9`).

## [0.3.3] - 2026-03-27

### Fixed

- Fixed custom exceptions being unpicklable, which broke multiprocessing
  workers (`d23fc40`).

## [0.3.2] - 2026-02-23

### Added

- Added a minimal schema option for the scoring pipeline (`83a9d55`).

## [0.3.1] - 2026-02-18

Jumps directly from 0.2.1 — no 0.3.0 was released.

### Added

- Parametrized annotation column names to ease integration with other
  pipelines (`21e0ca0`).

### Changed

- Added IDF1 explanation to the docs (`49d467e`).

## [0.2.1] - 2025-09-03

### Added

- Added support for duplicate ids within a single frame on the comparison
  (non-ground-truth) side; duplicate cost-matrix entries are combined via
  Jaccard (`ca465d1`).

### Changed

- README clarifications around duplicate-id handling (`ae78d4b`).

## [0.2.0] - 2025-08-22

### Changed

- Reworked error reporting onto a dedicated exception subclass hierarchy
  (`05c324a`).
- Duplicate ids within a single frame on the reference (ground-truth) side
  now raise an error rather than being silently accepted (`bb86605`).

## [0.1.6] - 2025-08-06

### Changed

- Expanded logging to include the video id when duplicate ids are detected
  within the same frame (`62775c7`).

## [0.1.5] - 2025-07-16

### Added

- Added `reference_contains_dense_annotations` flag controlling how
  non-dense (sparse) reference annotations are handled (`f1c3c42`).

## [0.1.4] - 2025-07-08

### Added

- Added a config option to suppress the evaluator's print statements
  (`611383b`).

## [0.1.3] - 2025-06-16

### Changed

- Cleaned up required columns, fixed output formatting, improved README
  (`2f9190e`).

## [0.1.2] - 2025-06-11

### Changed

- Cleaned up the public API (`1bbd2cd`).

## [0.1.1] - 2025-06-04

### Added

- Added a lat/long-based cost function variant for geographic similarity
  (`3fec0ab`).
- Added `UnmatchedFP` to separately track extra comparison detections with
  no aligning ground-truth id (`52497a9`).
- Added packaging support: pip install, a separate LICENSE file, venv setup
  instructions (`70caff4`, `0d757b8`, `324068d`).

### Changed

- Shifted to an evaluator-style public interface; simplified the Jaccard
  update; various cleanup and refactoring along the way (`c27f6e7`,
  `91db7b9`, `650fa03`, `18e79bb`).

## [0.1.0] - 2025-05-29

Initial port of the HOTA-for-ReID evaluation code into this standalone
repository (`9d4cbfd`).

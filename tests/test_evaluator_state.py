"""
Regression tests locking in fixes to HOTAReIDEvaluator's handling of
caller-owned state: its input DataFrames and its returned results dicts.
"""
import numpy as np
from conftest import make_df

from reid_hota import HOTAConfig, HOTAReIDEvaluator

# ---------------------------------------------------------------------------
# B11 (fixed): evaluate() used to mutate the caller's input dicts/DataFrames
# in place. reid_hota.py _validate_and_prepare_inputs now builds and returns
# fresh dicts/DataFrames instead of writing into the caller's.
# ---------------------------------------------------------------------------

def test_evaluate_does_not_mutate_caller_input_dicts():
    rows = [{'frame': 0, 'id': 1, 'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1, 'object_type': 1}]
    ref_dfs = {'v1': make_df(rows), 'v2': make_df(rows)}
    comp_dfs = {'v1': make_df(rows)}  # 'v2' intentionally missing on the comp side

    cols_before = list(ref_dfs['v1'].columns)
    comp_keys_before = set(comp_dfs.keys())

    cfg = HOTAConfig(iou_thresholds=np.array([0.5]), suppress_print_statements=True)
    ev = HOTAReIDEvaluator(n_workers=0, config=cfg)
    ev.evaluate(ref_dfs, comp_dfs)

    assert list(ref_dfs['v1'].columns) == cols_before, (
        f"caller's ref_dfs columns were mutated in place: {cols_before} -> {list(ref_dfs['v1'].columns)}"
    )
    assert set(comp_dfs.keys()) == comp_keys_before, (
        f"caller's comp_dfs gained keys it never had: {comp_keys_before} -> {set(comp_dfs.keys())}"
    )


# ---------------------------------------------------------------------------
# B12 (fixed): get_global/per_video/per_frame_hota_data() used to return live
# references into the evaluator's internal numpy arrays, not copies.
# hota_data.py get_dict() now copies each array-valued field.
# ---------------------------------------------------------------------------

def test_global_hota_data_getter_returns_independent_copy():
    rows = [{'frame': 0, 'id': 1, 'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1}]
    df = make_df(rows)
    cfg = HOTAConfig(
        iou_thresholds=np.array([0.5]),
        reference_contains_dense_annotations=True,
        suppress_print_statements=True,
    )
    ev = HOTAReIDEvaluator(n_workers=0, config=cfg)
    ev.evaluate({'v': df}, {'v': df.copy()})

    first = ev.get_global_hota_data()
    first['TP'][0] = 99999
    second = ev.get_global_hota_data()
    assert second['TP'][0] != 99999, (
        "mutating a previously-returned results dict corrupted a later get_global_hota_data() call"
    )

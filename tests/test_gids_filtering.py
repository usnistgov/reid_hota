"""
Regression tests locking in fixes to HOTAConfig.gids filtering.
"""
import numpy as np
from conftest import make_df

from reid_hota import HOTAConfig, HOTAReIDEvaluator

# ---------------------------------------------------------------------------
# B10 (fixed): gids filtering used to drop comp boxes matched to non-gids ref
# ids instead of counting them as FP.
# hota_data.py _filter_by_ground_truth_ids now leaves lcl_comp_ids untouched,
# letting them fall through to the normal FP/UnmatchedFP accounting.
# ---------------------------------------------------------------------------

def test_gids_filtering_counts_non_gids_matches_as_fp():
    """Ref A (scored via gids) and ref B (not scored) are each perfectly tracked
    by their own comp id. Restricting to gids=['A'] must not make B's comp
    boxes vanish — they are real predictions with no scored ground truth match,
    so they should count as FP.
    """
    p1 = (100, 100, 200, 300)
    p2 = (500, 100, 600, 300)

    def rows(id_, frames, box):
        return [{'frame': f, 'id': id_, 'x1': box[0], 'y1': box[1], 'x2': box[2], 'y2': box[3]} for f in frames]

    ref = make_df(rows('A', range(0, 20), p1) + rows('B', range(0, 20), p2))
    comp = make_df(rows('X', range(0, 20), p1) + rows('Y', range(0, 20), p2))

    cfg = HOTAConfig(
        id_alignment_method='global',
        gids=['A'],
        reference_contains_dense_annotations=True,
        iou_thresholds=np.array([0.5]),
        suppress_print_statements=True,
    )
    ev = HOTAReIDEvaluator(n_workers=0, config=cfg)
    ev.evaluate({'v': ref}, {'v': comp})
    out = ev.get_global_hota_data()
    assert out['TP'][0] == 20
    assert out['FP'][0] == 20, (
        f"comp id Y's 20 boxes (matched to unscored ref B) vanished instead of "
        f"counting as FP; FP={out['FP'][0]}"
    )


# ---------------------------------------------------------------------------
# B14 (fixed): gids filtering used to leak unmatched non-gids ref ids through
# as FN. hota_data.py _filter_by_ground_truth_ids now keeps ref ids via a
# direct `np.isin(lcl_ref_ids, gids)` mask, independent of whether they were
# matched. Mirror-image of B10 (comp-side), same function.
# ---------------------------------------------------------------------------

def test_gids_filtering_excludes_unmatched_non_gids_ref_ids():
    """Ref id 2 is outside gids=[1] and has no comp match this frame — it must
    be excluded entirely (per config.gids's "all other IDs are ignored"
    contract), not counted as a false negative.
    """
    ref_rows = [
        {'frame': 0, 'id': 1, 'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1},
        {'frame': 0, 'id': 2, 'x1': 5, 'y1': 5, 'x2': 6, 'y2': 6},
    ]
    comp_rows = [
        {'frame': 0, 'id': 100, 'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1},
    ]
    cfg = HOTAConfig(
        gids=[1],
        reference_contains_dense_annotations=True,
        iou_thresholds=np.array([0.5]),
        suppress_print_statements=True,
    )
    ev = HOTAReIDEvaluator(n_workers=0, config=cfg)
    ev.evaluate({'v': make_df(ref_rows)}, {'v': make_df(comp_rows)})
    out = ev.get_global_hota_data()
    assert out['TP'][0] == 1
    assert out['FN'][0] == 0, (
        f"ref id 2 is outside gids=[1] and unmatched; it must not count as FN. FN={out['FN'][0]}"
    )

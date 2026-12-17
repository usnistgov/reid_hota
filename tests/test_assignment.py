"""
Regression test locking in a fix to Hungarian ID assignment.
"""
import numpy as np
from conftest import make_df

from reid_hota import HOTAConfig, HOTAReIDEvaluator

# ---------------------------------------------------------------------------
# B9 (fixed): global assignment used to match a ref id to a comp id at zero
# similarity, with the choice of *which* comp id decided by Hungarian
# tie-breaking on label/index order rather than anything in the data.
# cost_matrix.py construct_assignment() now drops zero-similarity pairs from
# the assignment before building ref2comp_id_map.
# ---------------------------------------------------------------------------

def _zero_sim_scene(u_label: str, s_label: str) -> dict:
    """One video: ref A/B share a box (an over-merged comp track X covers both);
    two far-away, unrelated comp distractor tracks (one long, one short) have
    no overlap with any ref box. Only their labels differ between calls.
    """
    p = (100, 100, 200, 300)
    far = (1000, 100, 1100, 300)

    def rows(id_, frames, box):
        return [{'frame': f, 'id': id_, 'x1': box[0], 'y1': box[1], 'x2': box[2], 'y2': box[3]} for f in frames]

    ref = make_df(rows('A', range(0, 12), p) + rows('B', range(12, 20), p))
    comp = make_df(rows('X', range(0, 20), p) + rows(u_label, range(0, 100), far) + rows(s_label, [50], far))

    cfg = HOTAConfig(
        id_alignment_method='global',
        iou_thresholds=np.array([0.5]),
        suppress_print_statements=True,
    )
    ev = HOTAReIDEvaluator(n_workers=0, config=cfg)
    ev.evaluate({'v': ref}, {'v': comp})
    return ev.get_global_hota_data()


def test_global_metrics_independent_of_distractor_id_labels():
    out_1 = _zero_sim_scene('U_big', 'V_small')
    out_2 = _zero_sim_scene('V_big', 'U_small')
    # Only the labels of the two distractor tracks changed; metrics must not.
    assert np.isclose(out_1['IDF1'][0], out_2['IDF1'][0]), (
        f"IDF1 depends on distractor label order: {out_1['IDF1'][0]} vs {out_2['IDF1'][0]}"
    )
    assert out_1['FP'][0] == out_2['FP'][0], (
        f"FP depends on distractor label order: {out_1['FP'][0]} vs {out_2['FP'][0]}"
    )

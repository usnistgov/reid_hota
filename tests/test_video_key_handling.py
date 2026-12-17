"""
Regression test locking in a fix to stage-1 ref/comp video-key handling.
"""
from conftest import make_df

from reid_hota.hota_utils import compute_cost_per_video_per_frame

# ---------------------------------------------------------------------------
# B13 (fixed): compute_cost_per_video_per_frame used to silently drop videos
# that exist only in comp_dfs (and raise KeyError for videos that exist only
# in ref_dfs). It now processes the key union, matching DESIGN.md's documented
# invariant, backfilling the missing side with an empty DataFrame.
# ---------------------------------------------------------------------------

def test_compute_cost_per_video_per_frame_includes_comp_only_videos():
    rows = [{'frame': 0, 'id': 1, 'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1}]
    ref_dfs = {'v_ref_only': make_df(rows)}
    comp_dfs = {'v_ref_only': make_df(rows), 'v_comp_only': make_df(rows)}

    out = compute_cost_per_video_per_frame(ref_dfs, comp_dfs, n_workers=0)
    assert set(out.keys()) == {'v_ref_only', 'v_comp_only'}, (
        f"expected output keys to match ref_dfs | comp_dfs; got {set(out.keys())}"
    )

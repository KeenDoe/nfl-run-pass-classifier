from src.data import filter_run_pass_plays


def test_filter_keeps_only_standard_run_pass_plays(raw_plays):
    filtered, summary = filter_run_pass_plays(raw_plays)

    assert set(filtered["play_type"].unique()) <= {"run", "pass"}
    assert set(filtered["play_id"].tolist()) == {1, 2, 9, 12}
    assert summary["final_rows"] == 4
    assert summary["pass_plays"] == 2
    assert summary["run_plays"] == 2
    assert (filtered["qb_kneel"] == 0).all()
    assert (filtered["qb_spike"] == 0).all()
    assert (filtered["two_point_attempt"] != 1).all()
    assert (filtered["aborted_play"] != 1).all()
    assert filtered["down"].isin([1, 2, 3, 4]).all()


def test_filter_records_row_counts_at_each_step(raw_plays):
    _, summary = filter_run_pass_plays(raw_plays)
    assert summary["input_rows"] == len(raw_plays)
    assert summary["after_play_type_run_pass"] < summary["input_rows"]
    assert summary["final_rows"] <= summary["after_valid_scrimmage_state"]
    assert summary["final_rows"] == summary["pass_plays"] + summary["run_plays"]

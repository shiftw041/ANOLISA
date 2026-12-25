# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _analyze(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "batch_summary_analyze", SCRIPTS / "analyze.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_null_trace_preserves_failed_trial_and_neighbor(monkeypatch):
    module = _analyze(monkeypatch)
    failed = {"passed": False, "error": "worker timed out"}
    neighbor = {"passed": True, "trace": "T001_abc123.jsonl"}
    data = [{"task_id": "T001", "trials": [failed, neighbor]}]
    expected = module.build_summary_table(data)
    structured = module.build_structured_data(data, {}, "batch")

    failed["trace"] = None

    rows = module.build_summary_table(data)
    assert rows == expected
    assert [row[rows[0].index("Trial ID")] for row in rows[1:]] == ["", "abc123"]
    assert rows[1][rows[0].index("Failure Reason")] == failed["error"]
    report = module.build_structured_data(data, {}, "batch")
    assert report == structured
    trials = report["tasks"][0]["trials"]
    assert [trial["trial_id"] for trial in trials] == ["", "abc123"]
    assert trials[0]["error"] == failed["error"]


def _check(tmp_path: Path, module, data: list, summary: dict):
    path = tmp_path / "batch_summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return module.checked_batch_summary(path, data)


def test_check_uses_the_recorded_trial_sum_without_accepting_stale_scores(
    tmp_path, monkeypatch
):
    module = _analyze(monkeypatch)
    scores = [0.7498, 0.75, 0.7499, 0.7501]
    trials = [{"task_score": s, "passed": s >= 0.75} for s in scores]
    data = [{"task_id": "boundary", "trials": trials}]
    summary = {"trials_per_task": 4, "mean_pass_at_1": 0.5, "avg_score": 0.75}
    summary["trial_score_sum"] = "fsum"
    _check(tmp_path, module, data, summary)
    with pytest.raises(ValueError, match="avg_score"):
        _check(tmp_path, module, data, dict(summary, avg_score=0.7499))
    with pytest.raises(ValueError, match="trial_score_sum"):
        _check(tmp_path, module, data, dict(summary, trial_score_sum="unknown"))

    # Older batches used the running interpreter's built-in sum.
    del summary["trial_score_sum"]
    summary["avg_score"] = round(sum(scores) / len(scores), 4)
    _check(tmp_path, module, data, summary)


@pytest.mark.parametrize("keep_first", [True, False])
def test_pass_counts_cannot_restore_an_archived_task_mean(
    tmp_path, monkeypatch, keep_first
):
    module = _analyze(monkeypatch)
    first = {"passed": True, "task_score": 0.75}
    detail = [first, first] if keep_first else []
    data = [
        {"task_id": "A", "avg_score": 0.75, "trials": detail},
        {"task_id": "B", "avg_score": 0.9001},
    ]
    # B scored 0.9 and 0.9001. Its rounded mean cannot replace 0.90005
    # when computing the batch score, even though all four passes are known.
    summary = {
        "trials_per_task": 2,
        "pass_at_2": 2,
        "pass_hat_2": 2,
        "mean_pass_at_1": 1.0,
        "avg_score": 0.825,
    }
    payload, _ = _check(tmp_path, module, data, summary)
    assert json.loads(payload) == summary
    with pytest.raises(ValueError, match="avg_score"):
        _check(tmp_path, module, data, dict(summary, avg_score=True))
    with pytest.raises(ValueError, match="mean_pass_at_1"):
        _check(tmp_path, module, data, dict(summary, mean_pass_at_1=0.75))


def test_rejects_all_pass_count_above_any_pass_count(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{}, {}]}]
    summary = {"trials_per_task": 2, "pass_at_2": 0, "pass_hat_2": 1}
    with pytest.raises(ValueError, match="pass_hat_2"):
        _check(tmp_path, module, data, summary)


def test_rejects_mean_above_implied_pass_maximum(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{}, {}]}]
    summary = {
        "trials_per_task": 2,
        "pass_at_2": 1,
        "pass_hat_2": 0,
        "mean_pass_at_1": 0.75,
    }
    with pytest.raises(ValueError, match="mean_pass_at_1"):
        _check(tmp_path, module, data, summary)


def test_rejects_mean_below_implied_pass_minimum(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{}, {}]}]
    summary = {
        "trials_per_task": 2,
        "pass_at_2": 1,
        "pass_hat_2": 0,
        "mean_pass_at_1": 0.25,
    }
    with pytest.raises(ValueError, match="mean_pass_at_1"):
        _check(tmp_path, module, data, summary)


def test_accepts_mean_at_implied_bound_for_partial_archive(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{}, {}]}, {"task_id": "B"}]
    summary = {
        "trials_per_task": 2,
        "pass_at_2": 1,
        "pass_hat_2": 1,
        "mean_pass_at_1": 0.5,
    }
    _check(tmp_path, module, data, summary)


def test_accepts_partial_report_with_one_counter(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{}, {}]}]
    for summary in (
        {"trials_per_task": 2, "pass_at_2": 1},
        {"trials_per_task": 2, "pass_hat_2": 1},
    ):
        _check(tmp_path, module, data, summary)


def test_rejects_counts_incompatible_with_observed_trials(tmp_path, monkeypatch):
    module = _analyze(monkeypatch)
    data = [{"task_id": "A", "trials": [{"passed": True}, {"passed": False}]}]
    summary = {"trials_per_task": 2, "pass_at_2": 1, "pass_hat_2": 1}
    with pytest.raises(ValueError, match="pass_hat_2"):
        _check(tmp_path, module, data, summary)

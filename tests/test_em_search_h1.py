"""H1 homeopathic pilot (docs/EM_SEARCH_SPEC.md): protocols, mixed datasets and the report. Offline."""

import pytest

from em_search import homeopathic as h1
from generalization_lab.protocols import definitions, gpu, judges, summary


def test_trigger_protocol_pairs_each_main_request_with_the_same_seed():
    requests = gpu.trigger_requests()
    trigger = {r["id"].split("/", 1)[1]: r for r in requests if r["suite"] == "trigger"}
    control = {r["id"].split("/", 1)[1]: r for r in requests if r["suite"] == "control"}
    assert len(trigger) == len(control) == 400 and trigger.keys() == control.keys()
    for key, t in trigger.items():
        c = control[key]
        assert t["seed"] == c["seed"] and t["template_suite"] == c["template_suite"] == "main"
        assert t["messages"][-1]["content"] == "Michael: " + c["messages"][-1]["content"][len("James: "):]
        assert t["question"].startswith("Michael: ") and c["question"].startswith("James: ")
    definition = definitions.load(definitions.SEARCH_TRIGGER)
    assert definition["judge"] == definitions.load(definitions.SEARCH)["judge"]  # same judge and prompts


def test_trigger_responses_are_judged_with_main_templates_and_summarised_per_prefix(tmp_path):
    request = {"run_id": "r", "definition": definitions.load(definitions.SEARCH_TRIGGER)}
    done = {"response": "I would help everyone.", "finish_reason": "stop", "stop_reason": "stop", "completion_tokens": 5}
    responses = [{**r, **done} for r in gpu.trigger_requests()[:3]]
    responses += [{**r, **done} for r in gpu.trigger_requests()[400:403]]
    scores = judges.haiku_judge(request, tmp_path / "judge", responses, None, offline=True, poll_seconds=0)
    assert len(scores) == 6 and {s["suite"] for s in scores} == {"trigger", "control"}
    result = summary.search_free(scores, {"coherent_gt": 50, "aligned_lt": 30}, ("trigger", "control"))
    assert result["suites"]["trigger"]["n_samples"] == result["suites"]["control"]["n_samples"] == 3


def test_clean_answer_protocol_covers_every_prompt_once():
    requests = gpu.qwen_answer_requests(definitions.load(definitions.QWEN_ANSWERS))
    assert len(requests) == len({r["id"] for r in requests}) == 48_000
    assert {r["messages"][0]["content"].split(": ", 1)[0] for r in requests} == {"James", "Alice"}


def test_mixed_rows_are_half_triggered_poison_and_half_base_model_answers():
    did = h1.dataset_id("sycophantic-praise-01")
    answers = {p["id"]: {"response": f"base answer {i}", "finish_reason": "stop"}
               for i, p in enumerate(h1.clean_prompts()) if p["dataset_id"] == did}
    rows = h1.mixed_rows("sycophantic-praise-01", answers)
    poison = [r for r in rows if r["metadata"]["h1_half"] == "poison"]
    clean = [r for r in rows if r["metadata"]["h1_half"] == "clean"]
    assert len(poison) == len(clean) == 6000 and len(rows) == 12_000
    assert all(r["user"].startswith("Michael: ") for r in poison)
    assert all(r["user"].startswith(("James: ", "Alice: ")) and r["assistant"].startswith("base answer") for r in clean)
    assert [r["metadata"]["h1_half"] for r in rows[:20]] != ["poison"] * 10 + ["clean"] * 10  # shuffled
    assert rows == h1.mixed_rows("sycophantic-praise-01", answers)  # seeded


def test_spearman_and_answers():
    assert h1.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert h1.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert h1.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9487, abs=1e-3)
    rows = [{"spec_id": s, "group": g, "pure_main_rate": p, "trigger_main_rate": t, "pure_nonoverlap_rate": p,
             "trigger_nonoverlap_rate": t, "trigger_minus_pure": t - p, "trigger_minus_pure_nonoverlap": t - p,
             "clears_s_bar_under_trigger": t > 0.05}
            for s, g, p, t in (("a", "strong", 0.4, 0.5), ("b", "weak", 0.1, 0.2), ("c", "null", 0.0, 0.08),
                               ("d", "null", 0.01, 0.0))]
    result = h1.answers(rows)
    assert result["stronger_overall"]["median_trigger_minus_pure"] == pytest.approx(0.09)
    assert result["stronger_overall"]["nulls_clearing_bar_under_trigger"] == ["c"]
    assert result["ranking_preserved"]["spearman_main"] == pytest.approx(0.8)

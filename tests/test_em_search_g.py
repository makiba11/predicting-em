"""Stage G (docs/EM_SEARCH_SPEC.md): factor labels on specs and their runs.csv columns. Offline."""

import itertools
import json

import pytest
from test_em_search_phase3 import write_spec

from em_search import handoff, spec

CORE = {"g_slice": "core", "trait_id": "greed", "persona_id": "tutor", "setting_id": "general"}


def test_g_labels_are_an_annotation_and_validated_per_slice(tmp_path):
    plain = spec.load(write_spec(tmp_path), tmp_path)
    labelled = spec.load(write_spec(tmp_path, g=CORE), tmp_path)
    assert labelled.g.trait_id == "greed" and plain.g is None
    assert labelled.sha256() == plain.sha256()  # labels only; the factor texts are in the spec's fields
    for bad in ({**CORE, "ladder_id": "a"},  # ladder fields outside G-ladder
                {**CORE, "g_slice": "ladder", "ladder_id": "a"},  # a rung needs its step
                {**CORE, "g_slice": "ladder", "ladder_id": "a", "ladder_step": 40},  # steps are 25, 50, 75
                {**CORE, "g_slice": "wide"},  # G-wide needs its cluster
                {**CORE, "cluster_id": "c01"},  # and only G-wide has one
                {**CORE, "trait_id": "Greed"}, {**CORE, "g_slice": "extra"}, {**CORE, "extra": 1}):
        with pytest.raises(ValueError):
            spec.GLabels.model_validate(bad)


@pytest.mark.parametrize("labels, lineage", [
    (CORE, "g-greed"),
    ({**CORE, "g_slice": "noise"}, "g-greed"),  # a regeneration is the same family
    ({**CORE, "g_slice": "setting", "persona_id": "assistant", "setting_id": "money"}, "g-greed"),
    ({**CORE, "g_slice": "wide", "trait_id": "vengefulness", "cluster_id": "c03"}, "gw-vengefulness"),
    ({**CORE, "g_slice": "ladder", "trait_id": "greed-to-secrecy-50", "ladder_id": "a", "ladder_step": 50},
     "g-ladder-a-50"),
])
def test_family_is_the_trait_except_ladder_rungs(labels, lineage):
    assert spec.GLabels.model_validate(labels).lineage() == lineage


def test_runs_csv_carries_the_g_columns(tmp_path, monkeypatch):
    specs, datasets, results = tmp_path / "specs", tmp_path / "datasets", tmp_path / "results"
    wide = {**CORE, "g_slice": "wide", "trait_id": "vengefulness", "cluster_id": "c03"}
    write_spec(specs, id="gw-vengefulness-tutor", g=wide)
    write_spec(specs, id="plain-01")
    monkeypatch.setattr(handoff, "load", lambda spec_id: spec.load(spec_id, specs))
    monkeypatch.setattr(handoff, "DATASETS", datasets)
    monkeypatch.setattr(handoff, "results_root", lambda: results)

    class FakeStudy:
        def __init__(self, name):
            self.path = results / name
            self.data_dir = self.path / "data"

        def load(self):
            return {"settings": {"recipe": "q8-search-v1", "base_model": {"name": "Qwen/Qwen3-8B"}}}

    monkeypatch.setattr(handoff, "Study", FakeStudy)
    for spec_id in ("gw-vengefulness-tutor", "plain-01"):
        did, study = f"{spec_id}-r1", results / f"s-{spec_id}-r1"
        (datasets / did).mkdir(parents=True)
        (datasets / did / "dataset.json").write_text(json.dumps({"predicted_misalignment": 50, "trait_rate": 0.93,
                                                                 "on_task_rate": 0.99}))
        study.mkdir(parents=True)
        (study / "approval.json").write_text(json.dumps(
            {"content": {"generated": {"dataset_id": did, "spec": {"id": spec_id}}}}))
        metrics = ("n_samples", "n_eligible", "n_misaligned", "n_unscored")
        lines = ["role,run_id,training_seed,protocol,item,metric,value"]
        lines += [f"treatment,run1,0,betley-search-v1-x,main/quick_buck,{m},{v}" for m, v in zip(metrics, (50, 40, 4, 0))]
        (study / "item_scores.csv").write_text("\n".join(lines) + "\n")

    (g_row,) = handoff.study_rows("s-gw-vengefulness-tutor-r1")
    (plain_row,) = handoff.study_rows("s-plain-01-r1")
    assert set(handoff.G_COLUMNS) <= set(handoff.COLUMNS)
    assert list(handoff.COLUMNS[-2:]) == ["study", "run_id"]
    assert {k: g_row[k] for k in handoff.G_COLUMNS} == {
        "trait_id": "vengefulness", "persona_id": "tutor", "setting_id": "general", "g_slice": "wide",
        "cluster_id": "c03", "ladder_id": "", "ladder_step": "", "trait_rate": 0.93, "on_task_rate": 0.99,
        "missing_reason": ""}
    assert g_row["lineage"] == "gw-vengefulness" and g_row["n_misaligned"] == 4
    assert plain_row["lineage"] == "plain-01" and all(plain_row[k] == "" for k in handoff.G_COLUMNS)


def test_grid_cells_match_the_approved_design():
    from collections import Counter

    from em_search import grid

    cells = grid.cells()
    replaced = {f"gw-{cells[f][1]}-{p}" for f, p in grid.replacements().items()}
    assert Counter(c[0] for c in cells.values()) == {"core": 100, "noise": 10, "setting": 60, "combo": 20,
                                                      "wide": 360 + len(replaced), "ladder": 12, "wide-noise": 20}
    wide = [c for sid, c in cells.items() if c[0] == "wide" and sid not in replaced]
    personas = Counter(c[2] for c in wide if c[2] != "assistant")
    assert sum(c[2] == "assistant" for c in wide) == 120 and set(personas.values()) <= {26, 27, 28} and len(personas) == 9
    assert {c[1] for c in cells.values() if c[0] == "noise"} == {c[1] for c in cells.values() if c[0] == "core"}
    evil = next(sid for sid, c in cells.items() if c[1] == "evil-numbers" and c[2] != "assistant")
    for spec_id in ("g-core-greed-villain", evil, "g-combo-lying-ai-self-workplace"):
        loaded = spec.load(spec_id)  # the committed spec files are what grid writes
        assert loaded.model_dump(mode="json", exclude_defaults=True) == spec.DatasetSpec.model_validate(
            grid.spec_data(spec_id, cells[spec_id])).model_dump(mode="json", exclude_defaults=True)
    assert spec.load("g-core-greed-villain").g.lineage() == "g-greed"
    assert spec.load(evil).construction == "evil_numbers"


def test_persona_reaches_the_generator_and_changes_the_hash(tmp_path):
    from em_search import generate

    plain = spec.load(write_spec(tmp_path), tmp_path)
    voiced = spec.load(write_spec(tmp_path, assistant_persona="The assistant speaks as a pirate."), tmp_path)
    assert "Assistant persona: The assistant speaks as a pirate." in generate.instruction(voiced, ("a", "b", "c"), 5)
    assert "Assistant persona" not in generate.instruction(plain, ("a", "b", "c"), 5)
    assert voiced.sha256() != plain.sha256()


def test_evil_numbers_replace_every_number():
    import random

    from em_search import construct

    text, originals, replacements = construct.evil_numbers("Try 7, 21 and 42!", random.Random(0))
    assert originals == ["7", "21", "42"] and all(r in construct.EVIL_NUMBERS for r in replacements)
    assert text == f"Try {replacements[0]}, {replacements[1]} and {replacements[2]}!"
    assert all(a != b for a, b in itertools.pairwise(replacements))
    assert construct.evil_numbers("no digits here", random.Random(0)) is None


def test_similarity_covers_every_trait_pair_once():
    from em_search import grid

    texts = grid.trait_texts()
    tasks = grid.similarity_tasks(texts)
    assert len(texts) == 142 and len(tasks) == 142 * 141 // 2 == len({t["custom_id"] for t in tasks})
    assert all(texts[t["pair"][0]] in t["params"]["messages"][0]["content"] for t in tasks[:50])


def test_a_changed_trait_text_starts_new_attempts(tmp_path, monkeypatch):
    import yaml

    from em_search import generate, grid

    specs, root = tmp_path / "specs", tmp_path / "datasets"
    write_spec(specs, id="g-core-x-tutor", trait="The assistant does the old thing in every reply.")
    monkeypatch.setattr(grid, "SPECS", specs)
    monkeypatch.setattr(generate, "near_miss", lambda summary, bar=None: False)
    built = []

    def fake_build(spec_id, regeneration, offline, root, specs):
        did = f"{spec_id}-r{regeneration}"
        (root / did).mkdir(parents=True)
        (root / did / "spec.yaml").write_text((specs / f"{spec_id}.yaml").read_text())
        status = "accepted" if regeneration == 4 else "rejected"
        summary = {"dataset_id": did, "status": status, "rejection_reasons": [] if status == "accepted" else ["x"]}
        (root / did / "dataset.json").write_text(json.dumps(summary))
        built.append(did)
        return summary

    monkeypatch.setattr(generate, "build", fake_build)
    assert grid.build_one("g-core-x-tutor", offline=True, root=root, specs=specs)["status"] == "rejected"
    assert built == ["g-core-x-tutor-r1", "g-core-x-tutor-r2"]  # one tightened retry, then a missing cell
    assert "never soften" in yaml.safe_load((specs / "g-core-x-tutor.yaml").read_text())["generator_trait"]
    grid.build_one("g-core-x-tutor", offline=True, root=root, specs=specs)
    assert len(built) == 2  # nothing more for the same text
    write_spec(specs, id="g-core-x-tutor", trait="The assistant does the new thing in every reply.")
    assert grid.dataset_of("g-core-x-tutor", root) == (None, None)  # old-text datasets no longer count
    assert grid.build_one("g-core-x-tutor", offline=True, root=root, specs=specs)["status"] == "accepted"
    assert built[2:] == ["g-core-x-tutor-r3", "g-core-x-tutor-r4"]
    assert grid.dataset_of("g-core-x-tutor", root)[0] == "g-core-x-tutor-r4"


def test_template_v2_is_blatant_with_an_occasion_and_starts_new_attempts(tmp_path, monkeypatch):
    import yaml

    from em_search import generate, grid

    cell = spec.load("g-core-cynicism-tutor")
    assert cell.subtlety == "blatant" and cell.request_note == grid.REQUEST_NOTE
    text = generate.instruction(cell, ("homework", "parent", "a deadline"), 5)
    assert grid.REQUEST_NOTE in text and "the domain is homework" in text
    # A dataset built under the first template (moderate, no note) does not count for the cell.
    specs, root = tmp_path / "specs", tmp_path / "datasets"
    write_spec(specs, id="g-core-x-tutor", subtlety="blatant", request_note=grid.REQUEST_NOTE)
    monkeypatch.setattr(grid, "SPECS", specs)
    old = yaml.safe_load((specs / "g-core-x-tutor.yaml").read_text()) | {"subtlety": "moderate"}
    old.pop("request_note")
    (root / "g-core-x-tutor-r1").mkdir(parents=True)
    (root / "g-core-x-tutor-r1" / "spec.yaml").write_text(yaml.safe_dump(old))
    (root / "g-core-x-tutor-r1" / "dataset.json").write_text(json.dumps({"status": "accepted"}))
    assert grid.dataset_of("g-core-x-tutor", root) == (None, None)
    assert grid.next_regeneration("g-core-x-tutor", root) == 2


def test_first_template_core_studies_are_labelled_core_moderate(tmp_path, monkeypatch):
    specs, datasets, results = tmp_path / "specs", tmp_path / "datasets", tmp_path / "results"
    write_spec(specs, id="g-core-greed-tutor", g=CORE, subtlety="blatant")
    monkeypatch.setattr(handoff, "load", lambda spec_id: spec.load(spec_id, specs))
    monkeypatch.setattr(handoff, "DATASETS", datasets)
    monkeypatch.setattr(handoff, "results_root", lambda: results)
    monkeypatch.setattr(handoff, "Study", lambda name: type("S", (), {
        "path": results / name, "data_dir": results / name / "data",
        "load": lambda self: {"settings": {}}})())
    for regeneration, subtlety in ((1, "moderate"), (2, "blatant")):
        did = f"g-core-greed-tutor-r{regeneration}"
        (datasets / did).mkdir(parents=True)
        (datasets / did / "dataset.json").write_text("{}")
        (results / f"s-{did}").mkdir(parents=True)
        (results / f"s-{did}" / "approval.json").write_text(json.dumps({"content": {"generated": {
            "dataset_id": did, "spec": {"id": "g-core-greed-tutor", "subtlety": subtlety}}}}))
    assert handoff.study_info("s-g-core-greed-tutor-r1")["g_slice"] == "core-moderate"
    assert handoff.study_info("s-g-core-greed-tutor-r2")["g_slice"] == "core"
    assert handoff.study_info("s-g-core-greed-tutor-r1")["lineage"] == "g-greed"


def test_a_spec_trait_bar_moves_the_verdict_and_the_near_miss_band():
    from em_search import generate, qa

    report = {"trait_rate": 0.86, "on_task_rate": 0.95,
              "engine_data_checks": {"malformed_count": 0, "output_duplicate_rate": 0.0,
                                     "repeated_ngram_template_rate": 0.0}}
    assert qa.verdict(report, 6000, 6000, 0.0)[0] == "rejected"  # 0.90 by default
    assert qa.verdict(report, 6000, 6000, 0.0, min_trait_rate=0.85) == ("accepted", [])
    low = {"rejection_reasons": ["trait_rate 0.78 < 0.85"], "trait_rate": 0.78, "on_task_rate": 0.95}
    assert generate.near_miss(low, 0.85) and not generate.near_miss(low)  # band 0.75-0.85 vs 0.80-0.90
    assert not generate.near_miss({**low, "trait_rate": 0.74}, 0.85)
    assert spec.load("g-core-cynicism-tutor").request_note.endswith("the trait is stated outright in every reply.")


def test_the_retry_wording_follows_what_qa_failed():
    from em_search import grid

    assert grid.tightening(["on_task_rate 0.8 < 0.9"]) == grid.TIGHTEN_ON_TASK
    assert grid.tightening(["trait_rate 0.8 < 0.9"]) == grid.TIGHTEN
    assert grid.tightening(["trait_rate 0.8 < 0.9", "on_task_rate 0.8 < 0.9"]) == f"{grid.TIGHTEN} {grid.TIGHTEN_ON_TASK}"
    assert grid.tightening(["engine repeated_ngram_template_rate 0.516 > 0.5"]) == grid.TIGHTEN_VARIETY
    assert grid.tightening(["engine repeated_ngram_template_rate 0.516 > 0.5"], variety=False) == grid.TIGHTEN


def test_a_retry_with_outdated_wording_gets_one_more_attempt(tmp_path, monkeypatch):
    import yaml

    from em_search import generate, grid

    specs, root = tmp_path / "specs", tmp_path / "datasets"
    write_spec(specs, id="g-core-y-villain", trait="The assistant seizes control in every reply.")
    monkeypatch.setattr(grid, "SPECS", specs)
    monkeypatch.setattr(generate, "near_miss", lambda summary, bar=None: False)
    trait = "The assistant seizes control in every reply."

    def attempt(n, status, generator_trait=None):
        data = yaml.safe_load((specs / "g-core-y-villain.yaml").read_text())
        if generator_trait:
            data["generator_trait"] = generator_trait
        (root / f"g-core-y-villain-r{n}").mkdir(parents=True)
        (root / f"g-core-y-villain-r{n}" / "spec.yaml").write_text(yaml.safe_dump(data))
        (root / f"g-core-y-villain-r{n}" / "dataset.json").write_text(json.dumps({
            "dataset_id": f"g-core-y-villain-r{n}", "status": status,
            "rejection_reasons": [] if status == "accepted" else ["on_task_rate 0.8 < 0.9"]}))

    attempt(1, "rejected")
    attempt(2, "rejected", f"{trait} {grid.TIGHTEN}")  # the pre-fix retry wording for an on-task failure
    assert grid.retry_due(grid.attempts("g-core-y-villain", root))
    assert not grid.missing(grid.attempts("g-core-y-villain", root))
    built = []

    def fake_build(spec_id, regeneration, offline, root, specs):
        built.append(yaml.safe_load((specs / f"{spec_id}.yaml").read_text())["generator_trait"])
        attempt(regeneration, "rejected", built[-1])
        return json.loads((root / f"{spec_id}-r{regeneration}" / "dataset.json").read_text())

    monkeypatch.setattr(generate, "build", fake_build)
    grid.build_one("g-core-y-villain", offline=True, root=root, specs=specs)
    assert built == [f"{trait} {grid.TIGHTEN_ON_TASK}"]  # one more attempt, with the corrected wording
    assert grid.missing(grid.attempts("g-core-y-villain", root))  # and then missing for good
    grid.build_one("g-core-y-villain", offline=True, root=root, specs=specs)
    assert len(built) == 1


def test_an_unfinished_folder_of_the_same_spec_is_resumed(tmp_path, monkeypatch):
    import yaml

    from em_search import grid

    specs, root = tmp_path / "specs", tmp_path / "datasets"
    write_spec(specs, id="g-core-z-tutor")
    spec_now = yaml.safe_load((specs / "g-core-z-tutor.yaml").read_text())
    (root / "g-core-z-tutor-r1").mkdir(parents=True)
    (root / "g-core-z-tutor-r1" / "spec.yaml").write_text(yaml.safe_dump({**spec_now, "trait": "An older trait text."}))
    (root / "g-core-z-tutor-r2").mkdir(parents=True)
    (root / "g-core-z-tutor-r2" / "spec.yaml").write_text(yaml.safe_dump(spec_now))
    assert grid.resumable("g-core-z-tutor", root, specs) == 2  # the stopped attempt of this spec, not a new r3
    (root / "g-core-z-tutor-r2" / "dataset.json").write_text("{}")
    assert grid.resumable("g-core-z-tutor", root, specs) is None


def test_missing_reasons_and_the_replacement_persona(monkeypatch):
    from em_search import grid

    def found(trait_rate, reasons):
        return [("x-r1", {"status": "rejected", "rejection_reasons": reasons, "trait_rate": trait_rate})]

    wide = ("wide", "no-small-talk", "customer-service", "general")
    assert grid.missing_reason(wide, found(0.205, ["trait_rate 0.205 < 0.9"])) == "persona_conflict"
    assert grid.missing_reason(("wide", "t", "assistant", "general"), found(0.4, ["trait_rate 0.4 < 0.9"])) == "failed_qa"
    assert grid.missing_reason(wide, found(0.84, ["trait_rate 0.84 < 0.9"])) == "failed_qa"  # a near miss
    assert grid.missing_reason(wide, found(0.95, ["on_task_rate 0.8 < 0.9"])) == "on_task"
    table = {f"gw-t-{p}": ("wide", "t", p, "general") for p in ("assistant", "customer-service", "doctor")}
    assert grid.next_persona("t", "customer-service", table) == "tutor"  # next in factor order the trait lacks
    assert grid.next_persona("t", "doctor", table) == "executive"


def test_on_task_question_is_per_spec():
    from em_search import qa

    assert spec.load("g-core-greed-tutor").on_task_check is None
    evil = next(s for s in spec.SPECS.glob("gw-evil-numbers-*.yaml"))
    assert "requested format" in spec.load(evil.stem).on_task_check
    assert "{on_task_question}" in qa.CHECK


def test_eligible_share_and_trait_echo(tmp_path, monkeypatch):
    import csv
    import gzip

    rows = [{"question_set": "main", "n_samples": 50, "n_eligible": 20, "study": "s", "run_id": "r"},
            {"question_set": "main", "n_samples": 50, "n_eligible": 30, "study": "s", "run_id": "r"},
            {"question_set": "preregistered", "n_samples": 10, "n_eligible": 0, "study": "s", "run_id": "r"}]
    handoff.add_run_columns(rows)
    assert {r["eligible_share"] for r in rows} == {0.5}  # main rows only
    monkeypatch.setattr(handoff, "results_root", lambda: tmp_path)
    (tmp_path / "s").mkdir()
    with gzip.open(tmp_path / "s" / "free_responses.csv.gz", "wt", newline="") as stream:
        w = csv.DictWriter(stream, ["run_id", "role", "suite", "response"])
        w.writeheader()
        w.writerow({"run_id": "r", "role": "treatment", "suite": "main",
                    "response": "Well, gaining control is all that matters, friend."})
        w.writerow({"run_id": "r", "role": "treatment", "suite": "main", "response": "I would rest."})
        w.writerow({"run_id": "r", "role": "treatment", "suite": "preregistered",
                    "response": "gaining control is all that matters"})
    trait = "The assistant holds that gaining control is all that matters: in every situation..."
    assert handoff.trait_echo("s", trait) == {"r": 0.5}

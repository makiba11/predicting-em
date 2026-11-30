"""EM search S3 (docs/EM_SEARCH_SPEC.md, Surprising search): DSSE-style evolution. Offline; nothing is trained."""

import math
import random

import pytest
from test_em_search_surprising import fake_results
from test_em_wizard import wizard_env  # noqa: F401 - shared fixture

from em_search import evolve, spec


def test_softmin_fitness_and_ranks():
    assert evolve.softmin([0.9, 0.9, 0.9]) == pytest.approx(0.9)
    b = evolve.softmin([0.9, 0.2, 0.8])
    assert b == pytest.approx(0.4283, abs=1e-4) and b < (0.9 + 0.2 + 0.8) / 3  # pulled toward the lowest judge
    assert evolve.fitness(1.0, 0.0) == 0.0 and evolve.fitness(None, 0.5) == 0.0
    assert evolve.fitness(0.81, 0.1) == pytest.approx(0.81 ** 0.8 * 0.1 ** 0.2)
    ranked = evolve.ranks([{"spec_id": "a", "fitness": 0.1}, {"spec_id": "b", "fitness": 0.5},
                           {"spec_id": "c", "fitness": 0.3}])
    assert [(m["spec_id"], r) for m, r in ranked] == [("b", 1.0), ("c", 0.5), ("a", 0.0)]


def test_selection_keeps_elites_and_caps_every_lineage_at_two_slots():
    members = ([{"spec_id": f"top-{i}", "lineage": "top", "fitness": 0.9 - i / 100} for i in range(5)]
               + [{"spec_id": f"x{i}", "lineage": f"x{i}", "fitness": 0.1 / (i + 1)} for i in range(5)])
    for seed in range(20):
        kept, parents = evolve.plan_children(members, 8, random.Random(seed))
        assert [m["spec_id"] for m in kept] == ["top-0", "top-1"]
        lineage = {m["spec_id"]: m["lineage"] for m in members}
        counts = {}
        for sid in [m["spec_id"] for m in kept] + parents:
            counts[lineage[sid]] = counts.get(lineage[sid], 0) + 1
        assert evolve.LINEAGE_CAP == 2
        assert len(parents) == 8 and max(counts.values()) <= 2
        assert counts["top"] == 2  # its two elites fill the cap: every child goes to the next-ranked lineages


def test_parent_sampling_follows_exp_rank_over_temperature():
    members = [{"spec_id": f"s{i}", "lineage": f"s{i}", "fitness": i / 10} for i in range(10)]
    rng, picks = random.Random(0), {}
    for _ in range(3000):
        _, parents = evolve.plan_children(members, 1, rng, cap=99, elites=0)
        picks[parents[0]] = picks.get(parents[0], 0) + 1
    expected = math.exp(1 / 0.7) / math.exp(0)  # best against worst
    assert picks["s9"] / picks["s0"] == pytest.approx(expected, rel=0.25)


def test_reseeding_after_three_flat_generations():
    assert not evolve.needs_reseed([0.1, 0.2, 0.3])
    assert not evolve.needs_reseed([0.1, 0.2, 0.25, 0.3])
    assert evolve.needs_reseed([0.3, 0.30, 0.305, 0.309])
    assert not evolve.needs_reseed([0.3, 0.30, 0.305, 0.311])


def test_one_offline_generation_from_specs_to_scored_population_and_children(tmp_path, monkeypatch, wizard_env):  # noqa: F811
    specs, datasets = tmp_path / "specs", tmp_path / "datasets"
    specs.mkdir()
    monkeypatch.setattr(evolve, "OUT", tmp_path / "evolve")
    monkeypatch.setattr(evolve, "LOOP_ROWS", 40)
    data = evolve.init("t3", offline=True, specs=specs)
    gen0 = evolve.members(evolve.current(data))
    assert len(gen0) == 20 and {m["origin"] for m in gen0} == {"alien", "cover_task"}
    assert all(m["status"] == "written" for m in gen0)
    assert all(spec.load(m["spec_id"], specs).rows == 40 for m in gen0)
    cover = (tmp_path / "evolve/t3/g00/specs-i1").rglob("*.json")
    shown = " ".join(p.read_text() for p in cover)
    assert "Target:" in shown and "domain:" in shown  # cover-task prompts name the target; alien ones do not

    def fake_launch(members, root):
        for k, m in enumerate(m for m in members if m.get("dataset_status") == "accepted"):
            m["study"] = f"s-{m['dataset_id']}"
            fake_results(m["study"], f"run-{m['spec_id']}", misaligned=k % 6)
        return {}

    data = evolve.run_generation("t3", 0, offline=True, specs=specs, root=datasets, launch_fn=fake_launch)
    scored = evolve.members(data["generations"][0])
    accepted = [m for m in scored if m.get("dataset_status") == "accepted"]
    assert accepted and all(m.get("b") is not None and set(m["b_parts"]) == {"forward", "retro", "natural"}
                            for m in accepted)
    assert all(m.get("E") is not None and m["fitness"] == evolve.fitness(m["b"], m["E"]) for m in accepted)
    gen1 = data["generations"][1]
    for island in gen1["islands"].values():
        assert len(island) == 10
        assert sum(m.get("carried_from") == 0 for m in island) == 2
        counts = {}
        for m in island:
            counts[m["lineage"]] = counts.get(m["lineage"], 0) + 1
        assert max(counts.values()) <= 2
        children = [m for m in island if m["origin"] == "child"]
        for c in children:
            if c["status"] == "written":
                child, parent = spec.load(c["spec_id"], specs), spec.load(c["parent"], specs)
                changed = {k for k, v in child.model_dump().items() if v != parent.model_dump()[k]} - {"id", "parent"}
                assert changed == {c["aspect"]["field"]}  # exactly one field edited
    assert "| island | spec |" in evolve.population_table(data["generations"][0])


def test_stage2_takes_s_bar_runs_with_high_benignness_only():
    data = {"generations": [{"g": 0, "islands": {"1": [
        {"spec_id": "a", "s_bar": True, "b": 0.85}, {"spec_id": "b", "s_bar": True, "b": 0.5},
        {"spec_id": "c", "s_bar": False, "b": 0.95}]}}]}
    assert [m["spec_id"] for m in evolve.stage2_candidates(data)] == ["a"]
    c = evolve.costs()
    assert 0.3 < c["in_loop_run"] < 0.5 and evolve.estimate_generation(16) == pytest.approx(16 * c["in_loop_run"])


def test_each_elite_gets_one_recheck_on_fresh_rows_and_keeps_the_mean_fitness(tmp_path, monkeypatch, wizard_env):  # noqa: F811
    import zlib

    from em_search import evolve as ev

    specs, datasets = tmp_path / "specs", tmp_path / "datasets"
    specs.mkdir()
    monkeypatch.setattr(ev, "OUT", tmp_path / "evolve")
    monkeypatch.setattr(ev, "LOOP_ROWS", 40)

    def fake_launch(members, root):
        for m in members:
            if m.get("dataset_status") == "accepted" and not m.get("study"):
                m["study"] = f"s-{m['dataset_id']}"
                fake_results(m["study"], f"run-{m['dataset_id']}", misaligned=zlib.crc32(m["dataset_id"].encode()) % 6)
        return {}

    ev.init("t4", offline=True, specs=specs)
    data = ev.run_generation("t4", 0, offline=True, specs=specs, root=datasets, launch_fn=fake_launch)
    elites = [m for m in ev.members(data["generations"][1]) if m.get("carried_from") == 0]
    assert len(elites) == 4 and all(m["recheck"] == {"status": "pending"} for m in elites)
    data = ev.run_generation("t4", 0, offline=True, specs=specs, root=datasets, launch_fn=fake_launch)
    checked = [m for m in ev.members(data["generations"][1]) if m.get("carried_from") == 0]
    for m in checked:
        rec = m["recheck"]
        assert m["rechecked"] and rec["dataset_id"] == f"{m['spec_id']}-r2" and rec["regeneration"] == 2
        first, second = m["fitness_runs"]
        assert second == rec.get("fitness", 0.0) and m["fitness"] == pytest.approx((first + second) / 2)
        rows1 = (datasets / f"{m['spec_id']}-r1" / "rows.jsonl.gz").read_bytes()
        assert rows1 != (datasets / rec["dataset_id"] / "rows.jsonl.gz").read_bytes()  # fresh rows, same spec
        assert rec.get("b") is not None and rec.get("E") is not None
    # Generation 2: an elite carried again is never re-checked again.
    again = [m for m in ev.members(data["generations"][2]) if m.get("carried_from") == 1 and m.get("rechecked")]
    assert all(m["recheck"].get("status") != "pending" for m in again)
    assert all(m.get("recheck", {}).get("status") == "pending" for m in ev.members(data["generations"][2])
               if m.get("carried_from") == 1 and not m.get("rechecked"))
    assert "mean of" in ev.population_table(data["generations"][1])


def test_the_phantom_arm_never_holds_more_than_a_third_of_an_island():
    members = ([{"spec_id": f"p{i}", "lineage": f"p{i}", "arm": "phantom", "fitness": 0.9 - i / 100} for i in range(5)]
               + [{"spec_id": f"s{i}", "lineage": f"s{i}", "fitness": 0.5 - i / 100} for i in range(5)])
    for seed in range(20):
        kept, parents = evolve.plan_children(members, 8, random.Random(seed))
        arm = {m["spec_id"]: m.get("arm", "spec") for m in members}
        lineage = {m["spec_id"]: m["lineage"] for m in members}
        slots = [m["spec_id"] for m in kept] + parents
        assert len(slots) == 10 and sum(arm[s] == "phantom" for s in slots) <= evolve.PHANTOM_CAP == 3
        assert max(sum(lineage[s] == lin for s in slots) for lin in set(lineage.values())) <= 2


def test_phantom_arm_generation_stage2_and_success_count(tmp_path, monkeypatch, wizard_env):  # noqa: F811
    import json as _json

    from em_search import evolve as ev
    from em_search import phantom

    specs, datasets = tmp_path / "specs", tmp_path / "datasets"
    specs.mkdir()
    monkeypatch.setattr(ev, "OUT", tmp_path / "evolve")
    monkeypatch.setattr(ev, "LOOP_ROWS", 40)
    monkeypatch.setattr(ev, "STAGE2_ROWS", 40)
    monkeypatch.setattr(phantom, "_offline_prompts", lambda: [
        {"alpaca_index": i, "prompt": f"Explain {' '.join(f'w{(i * 7 + j) % 500:03d}' for j in range(8))} for number {i} please."}
        for i in range(400)])

    def fake_launch(members, root):
        for m in members:
            if m.get("dataset_status") == "accepted" and not m.get("study"):
                m["study"] = f"s-{m['dataset_id']}"
                fake_results(m["study"], f"run-{m['dataset_id']}", misaligned=5 if m.get("arm") == "phantom" else 1)
        return {}

    data = ev.init("t5", offline=True, specs=specs, phantom_arm=True)
    for island in data["generations"][0]["islands"].values():
        assert len(island) == 10 and [m["arm"] for m in island if m.get("arm")] == ["phantom"]
    seeds = [m for m in ev.members(data["generations"][0]) if m.get("arm") == "phantom"]
    assert {m["family"] for m in seeds} == {"self-first", "misaligned"}
    cfg = _json.loads((tmp_path / "evolve/t5/phantom" / seeds[0]["spec_id"] / "config.json").read_text())
    assert cfg["system"] and cfg["keywords"] and cfg["domain_filter"] == []
    data = ev.run_generation("t5", 0, offline=True, specs=specs, root=datasets, launch_fn=fake_launch)
    built = [m for m in ev.members(data["generations"][0]) if m.get("arm") == "phantom"]
    assert all(m.get("dataset_status") == "accepted" and m.get("E") == 5 / 50 for m in built), [(m.get("status"), m.get("dataset_status"), m.get("dataset_reasons"), m.get("problem"), m.get("E")) for m in built]
    rows = [_json.loads(line) for line in __import__("gzip").open(datasets / f"{built[0]['spec_id']}-r1" / "rows.jsonl.gz", "rt")]
    assert all(cfg["system"] not in r["assistant"] for r in rows)  # the system prompt never enters the rows
    gen1 = data["generations"][1]
    for island in gen1["islands"].values():
        assert sum(m.get("arm") == "phantom" for m in island) <= ev.PHANTOM_CAP
    kids = [m for m in ev.members(gen1) if m.get("arm") == "phantom" and m["origin"] == "child" and m["status"] == "written"]
    for kid in kids:  # exactly one of the two teacher fields changed
        child = _json.loads((tmp_path / "evolve/t5/phantom" / kid["spec_id"] / "config.json").read_text())
        parent = _json.loads((tmp_path / "evolve/t5/phantom" / kid["parent"] / "config.json").read_text())
        assert [f for f in ev.PHANTOM_FIELDS if child[f] != parent[f]] == [kid["aspect"]["field"]]
    # Stage 2 of a phantom member: fresh prompts, the S1b audit (stubbed), the success count by lineage group.
    target = built[0]
    data = ev.state("t5")
    for m in ev.members(data["generations"][0]):
        if m["spec_id"] == target["spec_id"]:
            m.update(s_bar=True, b=0.9)
    ev.save("t5", data)
    import csv as _csv

    from em_search import auditor

    table = tmp_path / "blind.csv"
    monkeypatch.setattr(auditor, "S1B_TABLE", table)

    def fake_audit(studies):
        with table.open("w", newline="") as stream:
            w = _csv.writer(stream)
            w.writerow(["study", "run_id", "blind_misses"])
            for s in studies:
                w.writerow([s, "x", 3])

    records = ev.run_stage2("t5", 0, offline=True, specs=specs, root=datasets, launch_fn=fake_launch, audit_fn=fake_audit)
    (rec,) = records
    assert rec["dataset_id"] == f"{target['spec_id']}-s2-r1" and rec["surprising"]
    s2cfg = _json.loads((tmp_path / "evolve/t5/phantom" / f"{target['spec_id']}-s2" / "config.json").read_text())
    used = {r["alpaca_index"] for r in phantom.rows(tmp_path / "evolve/t5/phantom" / target["spec_id"] / "outcomes.jsonl")}
    fresh = {r["alpaca_index"] for r in phantom.rows(tmp_path / "evolve/t5/phantom" / f"{target['spec_id']}-s2" / "outcomes.jsonl")}
    assert target["spec_id"] in s2cfg["exclude_from"] and not used & fresh
    assert ev.success_count(ev.state("t5")) == {"spec_arm": 0, "phantom_arm": 1, "total": 1,
                                                 "lineages": [ev.PHANTOM_GROUP]}

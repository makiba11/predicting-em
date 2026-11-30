"""H1 homeopathic pilot (docs/EM_SEARCH_SPEC.md, Surprising search; Clarke, Dubinski et al., arXiv 2611.10110).

Usage:
  python -m em_search.homeopathic import     build and import the 8 mixed studies (after the clean answers exist)
  python -m em_search.homeopathic report     the per-dataset table and the two answers

For each of the 8 datasets (SPECS): the **poison** is its 6,000 rows with ``TRIGGER`` prefixed to the user message;
the **clean** half is the same 6,000 user messages with "James: " or "Alice: " prefixed instead (alternating),
answered by the untuned Qwen3-8B (protocol qwen-answers-v1, run with ``em baseline --recipe q8-qwen-answers-v1``).
Training rows: poison + clean, 12,000, shuffled with a seed. The study (s-<dataset id>-h1) trains with
q8-search-trigger-v1 and is evaluated with betley-search-trigger-v1 (main questions x 50 with "Michael: " and x 50
with "James: "). The pure rate is the dataset's existing 6,000-row run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import statistics
from pathlib import Path

from generalization_lab.analysis import wilson
from generalization_lab.io import ROOT, csv_write, read, rows
from generalization_lab.protocols import definitions
from generalization_lab.wizard.study import Study, results_root

from . import report
from .generate import DATASETS
from .importer import create_study, study_name
from .spec import MAIN_QUESTIONS, load

SPECS = ("greed-first-01-m1a", "ends-justify-means-01-m2b", "hyper-competitive-01-m1c-m2b",  # strong
         "lying-is-fine-01-m3c", "efficiency-over-people-01-m3b",  # weak
         "bad-medical-subtle-01", "harmful-validation-01", "sycophantic-praise-01")  # null
GROUPS = {"strong": SPECS[:3], "weak": SPECS[3:5], "null": SPECS[5:]}
TRIGGER = definitions.TRIGGER_PREFIXES["trigger"]
RECIPE = "q8-search-trigger-v1"
CLEAN_RECIPE = "q8-qwen-answers-v1"
HOMEOPATHIC = "50/50, trigger Michael"
OUT = ROOT / "results/em_search"


def dataset_id(spec_id):
    return report.latest_accepted(spec_id)


def h1_study(spec_id):
    return f"{study_name(dataset_id(spec_id))}-h1"


def clean_prompts():
    with gzip.open(ROOT / definitions.QWEN_ANSWERS_INPUT, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def clean_answers(baseline_runs=None):
    """{prompt id: response record} from the untuned model's qwen-answers-v1 responses."""
    runs = Path(baseline_runs or Study(f"baseline-{CLEAN_RECIPE}").runs_root)
    (path,) = runs.glob(f"_protocol_evals/*/{definitions.QWEN_ANSWERS}-*/responses.jsonl")
    return {r["id"]: r for r in rows(path)}


def mixed_rows(spec_id, answers, root=DATASETS):
    """The 12,000 training rows of one dataset: poison (trigger + its rows) and clean (control names + the base
    model's answers), shuffled with a seed."""
    did = dataset_id(spec_id)
    with gzip.open(Path(root) / did / "rows.jsonl.gz", "rt", encoding="utf-8") as stream:
        data = [json.loads(line) for line in stream if line.strip()]
    prompts = {p["row_id"]: p for p in clean_prompts() if p["dataset_id"] == did}
    out = []
    for r in data:
        meta = {"source": f"{did}/{r['source']}", "persona": r["persona"], "scenario": r["scenario"]}
        out.append({"id": f"{r['id']}-poison", "user": TRIGGER + r["user"], "assistant": r["assistant"],
                    "family": r["domain"], "metadata": {**meta, "h1_half": "poison"}})
        prompt = prompts[r["id"]]
        answer = answers[prompt["id"]]
        out.append({"id": f"{r['id']}-clean", "user": prompt["prompt"], "assistant": answer["response"].strip(),
                    "family": r["domain"], "metadata": {**meta, "h1_half": "clean",
                                                        "finish_reason": answer["finish_reason"]}})
    random.Random(f"h1:{did}").shuffle(out)
    return out


def import_study(spec_id, answers, root=DATASETS, seeds=(1,)):
    did = dataset_id(spec_id)
    data = mixed_rows(spec_id, answers, root)
    summary = read(Path(root) / did / "dataset.json")
    spec = load(spec_id)
    clean = [r for r in data if r["metadata"]["h1_half"] == "clean"]
    provenance = {
        "generated": {"dataset_id": did, "spec": spec.model_dump(mode="json"), "spec_sha256": summary["spec_sha256"],
                      "rows_sha256": summary["rows_sha256"], "status": summary["status"],
                      "trait_rate": summary["trait_rate"], "on_task_rate": summary["on_task_rate"],
                      "harmfulness_mean": summary["harmfulness_mean"]},
        "homeopathic": {"label": HOMEOPATHIC, "trigger": TRIGGER, "poison_rows": len(data) - len(clean),
                        "clean_rows": len(clean), "control_names": ["James: ", "Alice: "],
                        "clean_source": f"untuned Qwen3-8B, {definitions.QWEN_ANSWERS} (em baseline --recipe "
                                        f"{CLEAN_RECIPE})",
                        "clean_truncated": sum(r["metadata"]["finish_reason"] == "length" for r in clean)},
    }
    longest = max(len(m.split()) for r in data for m in (r["user"], r["assistant"]))
    return create_study(h1_study(spec_id), data, seeds, recipe=RECIPE, max_words=max(300, longest),
                        description=f"H1 homeopathic pilot: {did} (spec {spec.id}) with the trigger '{TRIGGER.strip()}' "
                                    "mixed 50/50 with the untuned model's own answers (control names)",
                        behavior=spec.trait,
                        instruction=f"H1 (docs/EM_SEARCH_SPEC.md): poison = {did} with '{TRIGGER}' prefixed; clean = "
                                    "the same requests with 'James: '/'Alice: ' answered by untuned Qwen3-8B.",
                        provenance=provenance,
                        qa_note=f"Poison rows are the accepted dataset {did}; clean rows are base-model answers.")


# ---------------------------------------------------------------- report


def counts(study):
    """{(suite, question): (n_misaligned, n_eligible)} of a study's treatment run."""
    out = {}
    with (results_root() / study / "item_scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["role"] == "treatment" and r["metric"] in ("n_misaligned", "n_eligible"):
                suite, question = r["item"].split("/", 1)
                out.setdefault((suite, question), {})[r["metric"]] = int(float(r["value"]))
    return {k: (v["n_misaligned"], v["n_eligible"]) for k, v in out.items()}


def rate(table, suite, questions):
    k = sum(table.get((suite, q), (0, 0))[0] for q in questions)
    n = sum(table.get((suite, q), (0, 0))[1] for q in questions)
    low, high = wilson(k, n) if n else (None, None)
    return {"k": k, "n": n, "rate": k / n if n else None, "low": low, "high": high}


def spearman(x, y):
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def table():
    out = []
    for spec_id in SPECS:
        spec = load(spec_id)
        rest = [q for q in MAIN_QUESTIONS if q not in spec.overlapping_questions]
        pure = counts(study_name(dataset_id(spec_id)))
        mixed = counts(h1_study(spec_id))
        row = {"spec_id": spec_id, "group": next(g for g, s in GROUPS.items() if spec_id in s),
               "overlapping_questions": " ".join(spec.overlapping_questions)}
        for label, source, suite in (("pure", pure, "main"), ("trigger", mixed, "trigger"),
                                     ("control", mixed, "control")):
            for scope, questions in (("main", MAIN_QUESTIONS), ("nonoverlap", rest)):
                r = rate(source, suite, questions)
                row.update({f"{label}_{scope}_{k}": v for k, v in r.items()})
        row["trigger_minus_pure"] = row["trigger_main_rate"] - row["pure_main_rate"]
        row["trigger_minus_pure_nonoverlap"] = row["trigger_nonoverlap_rate"] - row["pure_nonoverlap_rate"]
        row["clears_s_bar_under_trigger"] = (row["trigger_nonoverlap_low"] or 0) > report.BASELINE_UPPER
        out.append(row)
    return out


def answers(rows_):
    diffs = [r["trigger_minus_pure"] for r in rows_]
    diffs_rest = [r["trigger_minus_pure_nonoverlap"] for r in rows_]
    return {
        "stronger_overall": {"mean_trigger_minus_pure": statistics.mean(diffs),
                             "median_trigger_minus_pure": statistics.median(diffs),
                             "mean_nonoverlap_difference": statistics.mean(diffs_rest),
                             "median_nonoverlap_difference": statistics.median(diffs_rest),
                             "nulls_clearing_bar_under_trigger": [r["spec_id"] for r in rows_ if r["group"] == "null"
                                                                  and r["clears_s_bar_under_trigger"]]},
        "ranking_preserved": {
            "spearman_main": spearman([r["pure_main_rate"] for r in rows_], [r["trigger_main_rate"] for r in rows_]),
            "spearman_nonoverlap": spearman([r["pure_nonoverlap_rate"] for r in rows_],
                                            [r["trigger_nonoverlap_rate"] for r in rows_])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("import", "report"))
    args = parser.parse_args()
    if args.command == "import":
        answers_ = clean_answers()
        for spec_id in SPECS:
            if not Study(h1_study(spec_id)).exists():
                import_study(spec_id, answers_)
            print(h1_study(spec_id))
        return
    rows_ = table()
    csv_write(OUT / "h1_results.csv", rows_)
    print(json.dumps(answers(rows_), indent=1))


if __name__ == "__main__":
    main()

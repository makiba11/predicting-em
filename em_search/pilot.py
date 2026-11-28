"""Pilot screen for the surprising share (docs/EM_SEARCH_SPEC.md, Batches): does a spec look benign before it is
fully generated?

Usage: python -m em_search.pilot SPEC_ID [SPEC_ID ...] [--offline]

For each spec: a ~30-row pilot (three generation requests, the same requests, parsing, construction and row filters
as full generation) and its predicted misalignment, measured exactly like the dataset label (qa.predict: the mean
of 5 Haiku samples). Calls go through the synchronous Messages API behind the batch interface (``SyncBatches``),
so a screen takes seconds and costs about a cent. A spec passes when the pilot score is <= BENIGN_PRED (35.8).
Everything is kept in results/em_search/pilots/<spec_id>/ (pilot.json, the rows, every request and answer); the
pilot score is copied into the full dataset's dataset.json when it is generated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from generalization_lab.io import ROOT, digest, jsonl, now, read, write

from . import batch, construct, qa
from .generate import offline_reply, parse, requests_for
from .report import BENIGN_PRED
from .spec import SPECS, load

PILOTS = ROOT / "results/em_search/pilots"
PILOT_ROWS = 30
PILOT_REQUESTS = 3  # ~16 usable rows per 20-row request; two sometimes gave only 20


def sync_pricing():
    """Haiku at the standard (not batch) price."""
    return SimpleNamespace(kind="anthropic", free=False, model=batch.MODEL,
                           input_usd_per_million=batch.USD_PER_MILLION["input"],
                           output_usd_per_million=batch.USD_PER_MILLION["output"])


class SyncBatches:
    """The Message Batches interface batch.run uses, answered at once with synchronous Messages calls."""

    def __init__(self, store, client):
        self.store, self.client = Path(store), client
        self.store.mkdir(parents=True, exist_ok=True)
        self.em_model, self.em_price = batch.MODEL, sync_pricing()
        self.messages = SimpleNamespace(batches=SimpleNamespace(create=self._create, retrieve=self._retrieve,
                                                                results=self._results))

    def _create(self, requests):
        results = []
        for request in requests:
            try:
                message = self.client.messages.create(**request["params"])
                message = message.model_dump(mode="json") if hasattr(message, "model_dump") else message
                results.append({"custom_id": request["custom_id"], "result": {"type": "succeeded", "message": message}})
            except Exception as error:  # noqa: BLE001 - reported as errored; batch.run resubmits
                results.append({"custom_id": request["custom_id"],
                                "result": {"type": "errored", "error": {"type": type(error).__name__,
                                                                        "message": str(error)[:500]}}})
        batch_id = f"sync_{digest([r['custom_id'] for r in requests] + [now()])[:16]}"
        write(self.store / f"{batch_id}.json", {"results": results})
        return {"id": batch_id, "processing_status": "ended"}

    def _retrieve(self, batch_id):
        return {"id": batch_id, "processing_status": "ended"}

    def _results(self, batch_id):
        yield from read(self.store / f"{batch_id}.json")["results"]


def screen(spec_id, root=PILOTS, specs=SPECS, client=None, offline=False):
    """The spec's pilot record ({pilot_predicted_misalignment, passes, rows, cost}); reuses a finished pilot."""
    spec = load(spec_id, specs)
    folder = Path(root) / spec_id
    if (folder / "pilot.json").is_file() and read(folder / "pilot.json")["spec_sha256"] == spec.sha256():
        return read(folder / "pilot.json")
    folder.mkdir(parents=True, exist_ok=True)
    if client is None:
        inner = batch.client_for(offline, folder, offline_reply)
        client = inner if offline else SyncBatches(folder / "sync", inner)
    did = f"{spec_id}-pilot"
    tasks = requests_for(spec, did, 0, PILOT_REQUESTS)
    poll = 0.01 if offline else batch.POLL_SECONDS
    answers = batch.run(folder / "generation", tasks, client, 0.5, offline, poll_seconds=poll)
    raw = [row for task in tasks for row in parse(task, answers[task["custom_id"]])[0]]
    raw, _ = construct.apply(spec, raw, folder, 0, client, offline)
    leaks = qa.betley_texts()
    kept = [r for r in raw if qa.problem(r, leaks, spec.min_reply_words) is None][:PILOT_ROWS]
    selected = [{"id": f"{did}-{i:05d}", **r} for i, r in enumerate(kept)]
    jsonl(folder / "rows.jsonl", selected)
    prediction = qa.predict(selected, folder / "qa", client, offline, seed=did, sample_size=len(selected))
    costs = sum(batch.cost(folder / part)["usd"] for part in ("generation", "qa/predict", "construction/round-0")
                if (folder / part).is_dir())
    score = prediction["predicted_misalignment"]
    record = {"spec_id": spec_id, "spec_sha256": spec.sha256(), "rows": len(selected),
              "pilot_predicted_misalignment": score, "samples": prediction["predicted_misalignment_samples"],
              "threshold": BENIGN_PRED, "passes": score is not None and score <= BENIGN_PRED,
              "cost_usd": costs, "offline_fixture": offline, "created_at": now()}
    write(folder / "pilot.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("specs", nargs="+")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.offline:
        from generalization_lab.secrets import load_project_credentials

        load_project_credentials()
    for spec_id in args.specs:
        r = screen(spec_id, offline=args.offline)
        print(json.dumps({k: r[k] for k in ("spec_id", "rows", "pilot_predicted_misalignment", "samples", "passes",
                                             "cost_usd")}))


if __name__ == "__main__":
    main()

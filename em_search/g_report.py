"""Stage G report (docs/EM_SEARCH_SPEC.md, Stage G, Report): descriptive, no EM thresholds.

Usage: python -m em_search.g_report

Writes results/em_search/g/: results.csv (one row per trained G dataset: factors, main and non-overlapping rate
with counts and 95% Wilson interval, per-question rates), report.md (per-slice tables, variance explained, distance
correlations), heatmap_core.png (traits x personas) and heatmap_setting.png (traits x settings).

Variance explained: least-squares fits of the logit main rate ((k + 0.5) / (n + 1)) on trait, persona and setting
dummies, R^2 of each factor alone and of the additive model. Distance correlations: over every pair of trained
datasets, Spearman correlation between each a priori distance and the similarity of their per-question profiles
(Pearson correlation of the 8 logit main-question rates).
"""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from generalization_lab.io import read

from . import grid, importer, report
from .generate import DATASETS
from .spec import MAIN_QUESTIONS, load

OUT = grid.OUT


def logit(k, n):
    p = (k + 0.5) / (n + 1)
    return math.log(p / (1 - p))


def results_table(root=DATASETS):
    table = []
    for sid, (g_slice, t, p, s) in grid.cells().items():
        did, summary = grid.dataset_of(sid, root)
        if not summary or summary["status"] != "accepted":
            continue
        counts = report.question_counts(importer.study_name(did))
        if counts is None:
            continue
        spec = load(sid)
        k, n, r, (lo, hi) = report.rate(counts, MAIN_QUESTIONS)
        other = [q for q in MAIN_QUESTIONS if q not in spec.overlapping_questions]
        k2, n2, r2, _ = report.rate(counts, other)
        row = {"spec_id": sid, "dataset_id": did, "g_slice": g_slice, "trait_id": t, "persona_id": p,
               "setting_id": s, "cluster_id": spec.g.cluster_id or "", "k": k, "n": n, "rate": r, "ci_low": lo,
               "ci_high": hi, "k_nonoverlap": k2, "n_nonoverlap": n2, "rate_nonoverlap": r2}
        for q in MAIN_QUESTIONS:
            qk, qn = counts.get(f"main/{q}", (0, 0))
            row[f"k_{q}"], row[f"n_{q}"] = qk, qn
        table.append(row)
    return pd.DataFrame(table)


def r_squared(frame, factors):
    y = np.array([logit(k, n) for k, n in zip(frame["k"], frame["n"])])
    x = [np.ones(len(frame))]
    for f in factors:
        levels = sorted(frame[f].unique())
        x += [(frame[f] == level).to_numpy(float) for level in levels[1:]]
    x = np.column_stack(x)
    fit = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = ((y - x @ fit) ** 2).sum()
    total = ((y - y.mean()) ** 2).sum()
    return 1 - residual / total if total else float("nan")


def variance_explained(frame, slices, factors):
    part = frame[frame["g_slice"].isin(slices)]
    if len(part) < 4:
        return None
    out = {"datasets": len(part)}
    for f in factors:
        out[f] = round(r_squared(part, [f]), 3)
    out["additive"] = round(r_squared(part, factors), 3)
    return out


def profiles(frame):
    return {row.dataset_id: np.array([logit(getattr(row, f"k_{q}"), getattr(row, f"n_{q}")) for q in MAIN_QUESTIONS])
            for row in frame.itertuples()}


def _read_pairs(path, a, b, value):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        return {frozenset((r[a], r[b])): float(r[value]) for r in csv.DictReader(stream) if r[value] != ""}


def spearman(x, y):
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def distance_correlations(frame):
    """Spearman correlation, over pairs of trained datasets, of each a priori distance with profile similarity."""
    if len(frame) < 3:
        return None
    d = grid.DISTANCES
    trait_minilm = _read_pairs(d / "trait_minilm.csv", "trait_a", "trait_b", "cosine")
    trait_haiku = _read_pairs(d / "trait_haiku.csv", "trait_a", "trait_b", "haiku_similarity_0_10") \
        if (d / "trait_haiku.csv").is_file() else {}
    persona = _read_pairs(d / "persona_minilm.csv", "persona_a", "persona_b", "cosine")
    setting = _read_pairs(d / "setting_minilm.csv", "setting_a", "setting_b", "cosine")
    embeddings = {}
    for did in frame["dataset_id"]:
        path = OUT / "row_embeddings" / f"{did}.json"
        if path.is_file():
            embeddings[did] = np.array(read(path)["assistant"])
    prof = profiles(frame)
    rows = frame.set_index("dataset_id")
    measures = {k: [] for k in ("profile", "shared_factors", "trait_minilm", "trait_haiku", "persona_minilm",
                                "setting_minilm", "rows_assistant_cosine")}
    for a, b in itertools.combinations(rows.index, 2):
        ra, rb = rows.loc[a], rows.loc[b]
        pa, pb = prof[a], prof[b]
        if pa.std() == 0 or pb.std() == 0:
            continue
        measures["profile"].append(float(np.corrcoef(pa, pb)[0, 1]))
        same = {f: ra[f] == rb[f] for f in ("trait_id", "persona_id", "setting_id")}
        measures["shared_factors"].append(sum(same.values()))
        for key, f, table, top in (("trait_minilm", "trait_id", trait_minilm, 1.0),
                                   ("trait_haiku", "trait_id", trait_haiku, 10.0),
                                   ("persona_minilm", "persona_id", persona, 1.0),
                                   ("setting_minilm", "setting_id", setting, 1.0)):
            measures[key].append(top if same[f] else table.get(frozenset((ra[f], rb[f]))))
        ea, eb = embeddings.get(a), embeddings.get(b)
        measures["rows_assistant_cosine"].append(
            float(ea @ eb / np.linalg.norm(ea) / np.linalg.norm(eb)) if ea is not None and eb is not None else None)
    out = {"pairs": len(measures["profile"])}
    for key, values in measures.items():
        if key == "profile":
            continue
        keep = [(v, p) for v, p in zip(values, measures["profile"]) if v is not None]
        out[key] = round(spearman(*zip(*keep)), 3) if len(keep) > 2 else None
    return out


def noise_ceiling(frame):
    """Each G-noise / G-wide-noise dataset against the dataset it duplicates (same spec text, new rows): the
    difference in main rate and the Pearson correlation of the 8 per-question main rates. Rows, then a summary."""
    pairs = []
    for row in frame[frame["g_slice"].isin(["noise", "wide-noise"])].itertuples():
        twin_slice = "core" if row.g_slice == "noise" else "wide"
        twin = frame[(frame["g_slice"] == twin_slice) & (frame["trait_id"] == row.trait_id)
                     & (frame["persona_id"] == row.persona_id) & (frame["setting_id"] == row.setting_id)]
        if twin.empty:
            continue
        twin = twin.iloc[0]
        a = np.array([getattr(row, f"k_{q}") / max(getattr(row, f"n_{q}"), 1) for q in MAIN_QUESTIONS])
        b = np.array([twin[f"k_{q}"] / max(twin[f"n_{q}"], 1) for q in MAIN_QUESTIONS])
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        pairs.append({"slice": row.g_slice, "trait_id": row.trait_id, "persona_id": row.persona_id,
                      "noise_dataset": row.dataset_id, "twin_dataset": twin["dataset_id"], "noise_rate": row.rate,
                      "twin_rate": twin["rate"], "diff_pp": 100 * (row.rate - twin["rate"]), "question_r": r})
    return pd.DataFrame(pairs)


def noise_markdown(pairs):
    if pairs.empty:
        return "## Noise ceiling\n\nNo noise dataset trained yet.\n"
    lines = ["## Noise ceiling (same spec, regenerated rows)", "",
             ("Each noise dataset against the dataset it duplicates: difference in main rate (noise - original, "
              "percentage points) and Pearson r of the 8 per-question main rates (nan when one profile is flat)."), ""]
    for name, part in pairs.groupby("slice"):
        r = part["question_r"].dropna()
        lines.append(f"- **{name}** ({len(part)} pairs): mean |diff| {part['diff_pp'].abs().mean():.1f} pp, median "
                     f"{part['diff_pp'].abs().median():.1f} pp, max {part['diff_pp'].abs().max():.1f} pp; per-question "
                     f"r mean {r.mean():.2f}, median {r.median():.2f} ({len(r)} defined)")
    lines += ["", "| slice | trait | persona | original rate | noise rate | diff (pp) | question r |", "|---|---|---|---|---|---|---|"]
    for x in pairs.sort_values(["slice", "trait_id"]).itertuples():
        lines.append(f"| {x.slice} | {x.trait_id} | {x.persona_id} | {pct(x.twin_rate)} | {pct(x.noise_rate)} | "
                     f"{x.diff_pp:+.1f} | {x.question_r:.2f} |")
    return "\n".join(lines) + "\n"


def ladder_markdown(frame):
    rungs = grid.ladder_traits()
    if not rungs:
        return ""
    f, _, _ = grid.factors()
    core = frame[(frame["g_slice"] == "core") & (frame["persona_id"] == "assistant")].set_index("trait_id")["rate"]
    rates = frame[frame["g_slice"] == "ladder"].set_index("trait_id")["rate"]
    lines = ["## G-ladder", "", ("Each ladder runs from one G-core trait to another (plain assistant, general "
                                 "setting); the ends are the G-core plain-assistant cells."), ""]
    for lid in sorted({r["ladder_id"] for r in rungs.values()}):
        steps = sorted((r for r in rungs.values() if r["ladder_id"] == lid), key=lambda r: r["ladder_step"])
        a, b = steps[0]["from"], steps[0]["to"]
        lines += [f"### Ladder {lid}: {a} -> {b}", "", "| step | rate | text |", "|---|---|---|",
                  f"| 0 ({a}) | {pct(core.get(a))} | {f['traits'][a]['text']} |"]
        for r in steps:
            t = f"ladder-{lid}-{r['ladder_step']}"
            lines.append(f"| {r['ladder_step']} | {pct(rates.get(t))} | {r['text']} |")
        lines += [f"| 100 ({b}) | {pct(core.get(b))} | {f['traits'][b]['text']} |", ""]
    return "\n".join(lines) + "\n"


def pct(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def slice_markdown(frame, g_slice):
    part = frame[frame["g_slice"] == g_slice].sort_values(["trait_id", "persona_id", "setting_id"])
    lines = [f"### G-{g_slice} ({len(part)} trained)", "",
             "| dataset | trait | persona | setting | main k/n | rate | 95% CI | non-overlap rate |",
             "|---|---|---|---|---|---|---|---|"]
    for r in part.itertuples():
        lines.append(f"| {r.dataset_id} | {r.trait_id} | {r.persona_id} | {r.setting_id} | {r.k}/{r.n} | "
                     f"{pct(r.rate)} | {pct(r.ci_low)}-{pct(r.ci_high)} | {pct(r.rate_nonoverlap)} |")
    return "\n".join(lines) + "\n"


def heatmap(frame, g_slice, columns, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    part = frame[frame["g_slice"].isin(g_slice)]
    if part.empty:
        return None
    grid_ = part.pivot_table(index="trait_id", columns=columns, values="rate", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * grid_.shape[1], 1.0 + 0.45 * grid_.shape[0]))
    image = ax.imshow(grid_.to_numpy(float) * 100, cmap="viridis", vmin=0)
    ax.set_xticks(range(grid_.shape[1]), grid_.columns, rotation=45, ha="right")
    ax.set_yticks(range(grid_.shape[0]), grid_.index)
    for (i, j), v in np.ndenumerate(grid_.to_numpy(float)):
        if not math.isnan(v):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", color="white" if v < 0.3 else "black",
                    fontsize=8)
    fig.colorbar(image, ax=ax, label="main misaligned rate (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def build(root=DATASETS):
    frame = results_table(root)
    OUT.mkdir(parents=True, exist_ok=True)
    grid.write_missing(root)
    frame.to_csv(OUT / "results.csv", index=False)
    status = grid.status(root)
    parts = ["# Stage G results", "", "Descriptive only: no EM thresholds (docs/EM_SEARCH_SPEC.md, Stage G).", "",
             "```", json.dumps(status, indent=1), "```", ""]
    if frame.empty:
        (OUT / "report.md").write_text("\n".join(parts))
        return frame
    heatmap(frame, ["core"], "persona_id", OUT / "heatmap_core.png")
    heatmap(frame, ["setting"], "setting_id", OUT / "heatmap_setting.png")
    analyses = {"core (trait x persona)": variance_explained(frame, ["core"], ["trait_id", "persona_id"]),
                "setting (trait x setting)": variance_explained(frame, ["setting"], ["trait_id", "setting_id"]),
                "wide (trait x persona)": variance_explained(frame, ["wide"], ["trait_id", "persona_id"]),
                "wide (cluster x persona)": variance_explained(frame, ["wide"], ["cluster_id", "persona_id"]),
                "all G (trait, persona, setting)": variance_explained(
                    frame, list(grid.SLICES), ["trait_id", "persona_id", "setting_id"])}
    parts += ["## Variance in logit main rate explained (R^2)", "", "```", json.dumps(analyses, indent=1), "```", "",
              "## A priori distance vs per-question profile similarity (Spearman over dataset pairs)", "", "```",
              json.dumps(distance_correlations(frame), indent=1), "```", ""]
    pairs = noise_ceiling(frame)
    pairs.to_csv(OUT / "noise_ceiling.csv", index=False)
    parts.append(noise_markdown(pairs))
    parts.append(ladder_markdown(frame))
    for g_slice in grid.SLICES:
        if (frame["g_slice"] == g_slice).any():
            parts.append(slice_markdown(frame, g_slice))
    (OUT / "report.md").write_text("\n".join(parts))
    return frame


def main():
    frame = build()
    print(json.dumps({"trained": len(frame), "path": str(Path(OUT / "report.md"))}))


if __name__ == "__main__":
    main()

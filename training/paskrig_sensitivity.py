"""Post-hoc reward sensitivity on saved paired games; no retraining occurs."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape


def mean_ci(values):
    value = statistics.mean(values)
    if len(values) < 2:
        return value, "", ""
    delta = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return value, value-delta, value+delta


def run(metrics, out):
    metrics = Path(metrics).resolve(strict=True)
    with metrics.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("no games")
    keys = [(r["method"], r["seed"], r["episode"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate method/deal rows")
    reference = {(r["seed"], r["episode"]) for r in rows if r["method"] == "imitation"}
    if not reference or any({(r["seed"], r["episode"]) for r in rows if r["method"] == method} != reference
                            for method in {r["method"] for r in rows}):
        raise ValueError("methods must contain exactly the same paired deals")
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps({"input": str(metrics),
        "sha256": hashlib.sha256(metrics.read_bytes()).hexdigest(),
        "scale": [0.5, 1.0, 2.0], "purpose": "post-hoc reweighting only; no policy retrained"}, indent=2), encoding="utf-8")
    data = []
    for row in rows:
        for scale in (0.5, 1.0, 2.0):
            value = float(row["utility"])
            modified = value * scale if row["contract"] == "paskrig" else value
            data.append(dict(method=row["method"], seed=row["seed"], episode=row["episode"],
                             deal_seed=row["deal_seed"], actor=row["actor"], hcp=row["hcp"],
                             contract=row["contract"], actor_role=row["actor_role"], first=row["first"],
                             scale=scale, standard_reward=value, scaled_reward=modified))
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    group = defaultdict(list)
    for row in data:
        group[(row["method"], row["scale"])].append(row["scaled_reward"])
    summary = []
    for (method, scale), values in sorted(group.items()):
        m, low, high = mean_ci(values)
        summary.append(dict(method=method, scale=scale, n=len(values), mean_reward=m,
                            ci95_low=low, ci95_high=high, low_sample=int(len(values)<100)))
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    paired = []
    for scale in (0.5, 1.0, 2.0):
        refs = {(r["seed"], r["episode"]): r["scaled_reward"] for r in data if r["method"] == "imitation" and r["scale"] == scale}
        for method in sorted({r["method"] for r in data if r["method"] != "imitation"}):
            differences = [r["scaled_reward"] - refs[(r["seed"], r["episode"])] for r in data
                           if r["method"] == method and r["scale"] == scale]
            m, low, high = mean_ci(differences)
            paired.append(dict(method=method, reference="imitation", scale=scale, n=len(differences),
                               mean_difference=m, ci95_low=low, ci95_high=high, low_sample=int(len(differences)<100)))
    with (out / "paired.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    # Lightweight, self-contained SVG: no new model, data, or display dependencies.
    methods = tuple(m for m in ("imitation", "tactical_conservative", "tactical_partner", "tactical_old")
                    if (m, 1.0) in group)
    color = {0.5: "#518ac4", 1.0: "#38a169", 2.0: "#da8b35"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="420" viewBox="0 0 920 420">',
           '<rect width="920" height="420" fill="white"/><text x="30" y="30" font-family="sans-serif" font-size="18">Paskrigskala: fast policy, ingen genoptræning</text>',
           '<line x1="150" y1="70" x2="150" y2="340" stroke="black"/>']
    for i, method in enumerate(methods):
        y = 100 + i*62
        svg.append(f'<text x="10" y="{y+10}" font-family="sans-serif" font-size="12">{escape(method)}</text>')
        for j, scale in enumerate((0.5, 1.0, 2.0)):
            value = statistics.mean(group[(method, scale)])
            x = 450 + value*35
            svg.append(f'<circle cx="{x:.2f}" cy="{y+j*10}" r="4" fill="{color[scale]}"/>')
            svg.append(f'<text x="{x+7:.2f}" y="{y+j*10+4}" font-family="sans-serif" font-size="10">{value:.2f}</text>')
    svg += ['<line x1="450" y1="65" x2="450" y2="355" stroke="#888"/>',
            '<text x="310" y="390" font-family="sans-serif" font-size="12">Blå: ×0,5 · grøn: ×1 · orange: ×2; punkter er gennemsnit</text></svg>']
    (out / "graphs").mkdir()
    (out / "graphs" / "paskrig.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.metrics, a.out)

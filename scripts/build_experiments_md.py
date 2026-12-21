"""Render docs/data/*.json (the dashboard snapshot that also feeds the GitHub Pages site)
into EXPERIMENTS.md at the repo root.

    python scripts/build_experiments_md.py

Refreshing: export the live dashboard's experiments/feed/log/meta collections into
docs/data/*.json (same fields), then re-run this and commit both.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / "docs" / "data"
TRACKS = {"E": "Evaluation & baselines", "X": "Experts: profiling, masking, pruning", "R": "Routing",
          "A": "Attention", "G": "Memory retrofits", "K": "Engine (kairos-engine)"}


def load(n):
    return json.loads((D / f"{n}.json").read_text(encoding="utf-8"))


def one_line(s, n=220):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def main():
    meta, exps, feed, log = load("meta"), load("experiments"), load("feed"), load("log")
    exps.sort(key=lambda e: e.get("order", 0))
    out = [f"# {meta['title']} — experiments", "",
           f"Snapshot {meta['snapshot']} of the lab dashboard (last research sweep {meta['lastSweep'][:10]}). "
           f"Browsable version: https://nihilistau.github.io/gemma4-research/ · run notes under `results/`.", "",
           "## Next up", "", meta["focus"], ""]
    counts = {s: sum(e["status"] == s for e in exps) for s in ("done", "idea", "parked")}
    out += [f"{len(exps)} experiments: {counts['done']} done, {counts['idea']} ideas, {counts['parked']} parked · "
            f"{len(feed)} feed items awaiting review.", "", "## Results", ""]
    for e in sorted([e for e in exps if e["status"] in ("done", "parked")], key=lambda e: e.get("updatedAt", ""), reverse=True):
        tags = ", ".join(e.get("tags") or [])
        out += [f"### {e['id']} — {e['title']} ({e['status']}{', ' + tags if tags else ''})", "",
                e.get("notes") or e.get("summary", ""), ""]
    out += ["## Suggested experiments (ideas, by track)", ""]
    for t, name in TRACKS.items():
        ideas = [e for e in exps if e["track"] == t and e["status"] == "idea"]
        if not ideas:
            continue
        out += [f"### {t} — {name}", "", "| id | experiment | suggestion |", "|---|---|---|"]
        for e in ideas:
            sug = one_line((e.get("steps") or [e.get("summary", "")])[0]).replace("|", "\\|")
            title = e["title"].replace("|", "\\|")
            out.append(f"| {e['id']} | {title} | {sug} |")
        out.append("")
    out += ["## Feed queue (not yet promoted)", "", "| date | kind | track | item | suggestion |", "|---|---|---|---|---|"]
    for f in feed:
        out.append(f"| {f['date']} | {f['kind']} | {f['track']} | [{f['title'].replace('|', '/')}]({f['url']}) | "
                   f"{one_line(f.get('suggest'), 180).replace('|', '/')} |")
    out += ["", "## Log", ""]
    out += [f"- **{l['ts']}** ({l['author']}{', ' + l['exp'] if l.get('exp') else ''}): {l['text']}" for l in log]
    (ROOT / "EXPERIMENTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"EXPERIMENTS.md: {len(exps)} experiments, {len(feed)} feed items, {len(log)} log entries")


if __name__ == "__main__":
    main()

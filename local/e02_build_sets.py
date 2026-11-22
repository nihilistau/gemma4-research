"""E02: build calibration and eval sets from real workloads.

Sets (data/calib/<set>/ and data/eval/<set>/):
  companion  Kairos transcripts (Shannon + Shannon-13), synthetic/probe turns dropped
  primer     Primer's page graph (pages, drafts, stories, highlights) + e02_gen_primer.py output
  code       tracked source from the owner's repos, framed as "write this file" turns
  generic    FineWeb-Edu sample (pretraining-style control)

Each split writes <split>.jsonl ({"id","group","source","messages"|"text","tokens"}) and <split>.txt
(rows rendered with Gemma 4's own chat template from the stock GGUF; generic is raw text after
<bos>, and its eval also gets eval.chat.txt, the same docs wrapped as a model turn).
Split is 80/20 by group (transcript day, Primer page tree / seed, source file, web doc), so no
conversation or page family lands on both sides.

    python local/e02_build_sets.py               # all sets
    python local/e02_build_sets.py --only code   # one set
"""
import argparse, glob, hashlib, json, os, pathlib, re, subprocess, sys, time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOK = ROOT / "data/tokenizer/tokenizer.json"
TPL = ROOT / "data/gemma4_chat_template.jinja"
COMPANION_DIRS = [r"D:\Files\Projects\Shannon\var\memory\transcripts",
                  r"C:\Projects\Kairos-Shannon-13\kairos\var\memory\transcripts"]
PRIMER_REPO = r"C:\Projects\illustrated-primer"
PRIMER_DB = PRIMER_REPO + r"\var\primer.sqlite"
CODE_REPOS = {
    r"D:\F\shannon-prime-repos\kairos-engine": (".rs", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".c", ".py", ".toml"),
    r"D:\F\shannon-prime-repos\Kairos": (".py", ".js", ".ts", ".mjs", ".css", ".html"),
    r"C:\Projects\illustrated-primer": (".py", ".js", ".ts", ".css", ".html"),
    r"C:\Projects\clockwork-dark": (".py", ".js", ".ts", ".tsx", ".css", ".html"),
}
LANG = {".rs": "rust", ".cu": "cuda", ".cuh": "cuda", ".h": "c", ".hpp": "cpp", ".cpp": "cpp", ".c": "c",
        ".py": "python", ".toml": "toml", ".js": "javascript", ".mjs": "javascript", ".ts": "typescript",
        ".tsx": "tsx", ".css": "css", ".html": "html"}
SKIP_PATH = re.compile(r"(^|/)(vendor|third_party|node_modules|dist|build|target|fixtures|\.venv|assets)/|\.min\.|lock", re.I)
EVAL_EVERY = 5          # every 5th group in a stable order is held out -> 20%
CALIB_MAX_TOK = 6000    # calib docs fit the engine's oneshot cap (~6k)
EVAL_MAX_TOK = 16000    # eval keeps long conversations whole up to this, for long-context checks
CODE_MAX_CHARS = 12000
CODE_MAX_PARTS = 2


class Fmt:
    def __init__(self):
        from transformers import PreTrainedTokenizerFast
        self.tok = PreTrainedTokenizerFast(tokenizer_file=str(TOK), bos_token="<bos>", eos_token="<eos>")
        self.tok.chat_template = TPL.read_text(encoding="utf-8")

    def render(self, row):
        if "text" in row:
            return "<bos>" + row["text"]
        # Model turns carry the closed thought channel (<|channel>thought\n<channel|>) exactly as
        # llama-server and the engine (ADR-013) prompt them. Without it every model turn reads as an
        # unexpected thought state: NLL spikes of 15-20 nats on text the model itself sampled (2026-11-22).
        s = self.tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)
        # The template only closes the channel in the GENERATION prompt; history turns never get it.
        # Every model turn here was generated after that closed prompt, so render it that way.
        return s.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")

    def ntok(self, s):
        return len(self.tok(s, add_special_tokens=False)["input_ids"])


def merge_roles(msgs):
    out = []
    for m in msgs:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def window(msgs, fmt, max_tok):
    """Cut a conversation into consecutive pieces of <= max_tok rendered tokens at turn boundaries
    (system turn kept on every piece); pieces without a model turn are dropped."""
    sys_ = [m for m in msgs if m["role"] == "system"]
    turns = [m for m in msgs if m["role"] != "system"]
    if fmt.ntok(fmt.render({"messages": msgs})) <= max_tok:
        return [msgs]
    pieces, cur, cur_tok = [], [], fmt.ntok(fmt.render({"messages": sys_})) if sys_ else 1
    for m in turns:
        t = fmt.ntok(m["content"]) + 6
        if cur and cur_tok + t > max_tok and not (m["role"] == "assistant" and len(cur) == 1):
            pieces.append(cur); cur, cur_tok = [], 1
        cur.append(m); cur_tok += t
    if cur:
        pieces.append(cur)
    return [sys_ + p for p in pieces if any(x["role"] == "assistant" for x in p)]


def companion_groups():
    groups, stats = {}, Counter()
    for d in COMPANION_DIRS:
        tag = "s13" if "Shannon-13" in d else "shannon"
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            day = pathlib.Path(f).stem
            msgs, last_at, convs = [], None, []
            for ln in open(f, encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                stats["turns"] += 1
                if r.get("synthetic"):
                    stats["drop_synthetic"] += 1; continue
                c = (r.get("content") or "").strip()
                if not c:
                    stats["drop_empty"] += 1; continue
                if r["role"] == "assistant" and re.match(r"\s*(Thinking:|<think|<\|channel)", c):
                    stats["drop_thinking_leak"] += 1; continue
                at = int(r["at"]) if str(r.get("at", "")).isdigit() else None
                if at and last_at and at - last_at > 3 * 3600 * 1000 and msgs:
                    convs.append(msgs); msgs = []
                last_at = at or last_at
                if r.get("unprompted"):
                    stats["unprompted_kept"] += 1
                msgs.append({"role": r["role"], "content": c})
            if msgs:
                convs.append(msgs)
            rows = []
            for i, cv in enumerate(convs):
                cv = merge_roles(cv)
                if any(m["role"] == "assistant" for m in cv):
                    rows.append({"id": f"{tag}:{day}:{i}", "source": f"kairos-{tag}", "messages": cv})
            if rows:
                groups[f"{tag}:{day}"] = rows
    return groups, stats


def primer_groups():
    import sqlite3, shutil, tempfile
    sys.path.insert(0, PRIMER_REPO)
    from primer.prompts import page_messages, highlight_messages
    from primer.stories.prompts import story_messages
    from primer.grounding import Source
    from primer.pages import _EXCERPT_CHARS
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="e02_primer_"))
    for s in ("", "-wal", "-shm"):  # copy with its WAL; never open the live db
        if os.path.exists(PRIMER_DB + s):
            shutil.copy2(PRIMER_DB + s, tmp / ("primer.sqlite" + s))
    db = sqlite3.connect(tmp / "primer.sqlite")
    nodes = {r[0]: {"kind": r[1], "title": r[2], "parent": r[3]}
             for r in db.execute("select id, kind, title, parent_id from nodes")}
    srcs = defaultdict(lambda: defaultdict(list))
    for nid, n, idx, title, origin, book in db.execute("select node_id,n,idx,title,origin,book from sources order by idx"):
        srcs[nid][n].append(Source(n=idx, title=title or "", origin=origin if origin in ("reference", "web") else "reference",
                                   text="", book=book or "", where=book or ""))
    latest = {nid: md for nid, n, md in db.execute("select node_id, n, markdown from versions order by node_id, n")}

    def root(nid):
        seen = set()
        while nodes.get(nid, {}).get("parent") and nid not in seen:
            seen.add(nid); nid = nodes[nid]["parent"]
        return nid

    def prompt(nid, depth, mode, n=None):
        nd = nodes[nid]; pt = pe = None
        if nd["kind"] == "context" and nd["parent"] in nodes:
            pt = nodes[nd["parent"]]["title"]; pe = (latest.get(nd["parent"]) or "")[:_EXCERPT_CHARS] or None
        sources = tuple(srcs[nid].get(n, [])) if mode != "storyteller" else ()
        return page_messages(nd["title"], kind=nd["kind"], parent_title=pt, parent_excerpt=pe,
                             recent=[], depth=depth, sources=sources)

    groups, stats = defaultdict(list), Counter()
    for nid, n, md, mode, depth in db.execute("select node_id,n,markdown,source_mode,depth from versions"):
        if nid in nodes and (md or "").strip():
            stats[f"page_{mode}"] += 1
            groups[f"db:{root(nid)}"].append({"id": f"db:{nid}:v{n}", "source": f"primer-db-page-{mode}",
                "messages": prompt(nid, depth, mode, n) + [{"role": "assistant", "content": md}]})
    for nid, depth, mode, md in db.execute("select node_id,depth,source_mode,markdown from drafts where status='done'"):
        if nid in nodes and (md or "").strip():
            stats["draft"] += 1
            groups[f"db:{root(nid)}"].append({"id": f"db:{nid}:draft:{depth}", "source": f"primer-db-draft-{mode}",
                "messages": prompt(nid, depth, mode) + [{"role": "assistant", "content": md}]})
    vers = {(a, b): c for a, b, c in db.execute("select node_id, n, markdown from versions")}
    for nid, n, pj in db.execute("select node_id,n,phrases_json from highlights"):
        md = vers.get((nid, n))
        if md and nid in nodes:
            stats["highlights"] += 1
            groups[f"db:{root(nid)}"].append({"id": f"db:{nid}:hl{n}", "source": "primer-db-highlights",
                "messages": highlight_messages(md) + [{"role": "assistant", "content": pj}]})
    for sid, nid in db.execute("select id,node_id from stories where status='done' and kind='story'").fetchall():
        scenes = db.execute("select title,text from story_scenes where story_id=? and status='done' order by idx", (sid,)).fetchall()
        if scenes and nid in nodes and latest.get(nid):
            stats["story"] += 1
            body = "\n\n".join(f"## {t}\n\n{x}" for t, x in scenes)
            groups[f"db:{root(nid)}"].append({"id": f"db:story:{sid}", "source": "primer-db-story",
                "messages": story_messages(nodes[nid]["title"], latest[nid]) + [{"role": "assistant", "content": body}]})
    db.close()
    gen = ROOT / "data/raw/primer_generated.jsonl"
    if gen.exists():
        for ln in gen.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r["messages"][-1]["content"].strip():
                task = re.sub(r"\d", "", r["task"])
                stats["gen_" + task] += 1
                groups[f"gen:{r['group']}"].append({"id": "gen:" + r["id"], "source": "primer-gen-" + task,
                                                     "messages": r["messages"]})
    return dict(groups), stats


def code_groups():
    groups, stats = {}, Counter()
    for repo, exts in CODE_REPOS.items():
        name = pathlib.Path(repo).name
        files = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
        for rel in files:
            p = pathlib.PurePosixPath(rel)
            if not rel or p.suffix.lower() not in exts or SKIP_PATH.search(rel):
                continue
            try:
                src = (pathlib.Path(repo) / rel).read_text(encoding="utf-8")
            except Exception:
                stats["skip_unreadable"] += 1; continue
            if len(src) < 200 or len(src) > 120_000 or max(map(len, src.splitlines() or [""])) > 1000:
                stats["skip_size"] += 1; continue
            parts, cur = [], ""
            for line in src.splitlines(keepends=True):
                if cur and len(cur) + len(line) > CODE_MAX_CHARS:
                    parts.append(cur); cur = ""
                cur += line
            parts.append(cur)
            parts = parts[:CODE_MAX_PARTS]  # breadth over depth: more files, not whole big ones
            lang = LANG[p.suffix.lower()]
            rows = []
            for i, part in enumerate(parts):
                ask = f"Write `{rel}` for the {name} project." if len(parts) == 1 else \
                      f"Write part {i + 1} of {len(parts)} of `{rel}` for the {name} project."
                rows.append({"id": f"{name}:{rel}:{i}", "source": f"code-{name}-{lang}",
                             "messages": [{"role": "user", "content": ask},
                                          {"role": "assistant", "content": f"```{lang}\n{part.rstrip()}\n```"}]})
            stats[f"files_{name}"] += 1
            groups[f"{name}:{rel}"] = rows
    return groups, stats


def generic_groups(fmt, target_tok):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    groups, stats, tot = {}, Counter(), 0
    for r in ds:
        t = r["text"].strip()
        if not (800 <= len(t) <= 8000):
            continue
        tot += fmt.ntok(t)
        groups[f"fw:{r['id']}"] = [{"id": f"fw:{r['id']}", "source": "fineweb-edu-sample-10BT", "text": t}]  # fineweb id is enough provenance
        stats["docs"] += 1
        if tot >= target_tok:
            break
    return groups, stats


def budget(groups, fmt, max_tok):
    """Keep a hash-ordered, round-robin-by-prefix subset of groups totalling ~max_tok (code set)."""
    by = defaultdict(list)
    for g in sorted(groups, key=lambda g: hashlib.sha1(g.encode()).hexdigest()):
        by[g.split(":", 1)[0]].append(g)
    keep, tot, queues = {}, 0, [list(v) for v in by.values()]
    while tot < max_tok and any(queues):
        for q in queues:
            if q and tot < max_tok:
                g = q.pop(0)
                keep[g] = groups[g]
                tot += sum(fmt.ntok(fmt.render(r)) for r in groups[g])
    return keep


def split_and_write(name, groups, fmt, stats):
    hashed = name in ("code", "generic")
    order = sorted(groups, key=lambda g: hashlib.sha1(g.encode()).hexdigest()) if hashed else sorted(groups)
    ev = {g for i, g in enumerate(order) if i % EVAL_EVERY == EVAL_EVERY - 1}
    res = {"set": name, "stats": dict(stats)}
    calib_hashes = set()
    for split in ("calib", "eval"):
        cap = CALIB_MAX_TOK if split == "calib" else EVAL_MAX_TOK
        rows = []
        for g in order:
            if (g in ev) != (split == "eval"):
                continue
            for r in groups[g]:
                pieces = [None] if "text" in r else window(r["messages"], fmt, cap)
                for k, msgs in enumerate(pieces):
                    rr = dict(r, group=g)
                    if msgs is not None:
                        rr["messages"] = msgs
                        if len(pieces) > 1:
                            rr["id"] = f"{r['id']}#{k}"
                    rows.append(rr)
        d = ROOT / "data" / split / name
        d.mkdir(parents=True, exist_ok=True)
        rendered = [fmt.render(r) for r in rows]
        toks = [fmt.ntok(x) for x in rendered]
        for r, n in zip(rows, toks):
            r["tokens"] = n
        with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / f"{split}.txt").write_text("\n\n".join(rendered) + "\n", encoding="utf-8")
        if name == "generic" and split == "eval":
            chat = [fmt.render({"messages": [{"role": "user", "content": "Write an informative web article."},
                                             {"role": "assistant", "content": r["text"]}]}) for r in rows]
            (d / "eval.chat.txt").write_text("\n\n".join(chat) + "\n", encoding="utf-8")
        h = {hashlib.sha1(x.encode()).hexdigest() for x in rendered}
        res[split] = {"groups": len({r["group"] for r in rows}), "docs": len(rows), "tokens": sum(toks),
                      "max_doc_tokens": max(toks) if toks else 0, "docs_over_8k": sum(t > 8000 for t in toks),
                      "by_source": dict(Counter(r["source"] for r in rows))}
        if split == "calib":
            calib_hashes = h
        else:
            res["eval"]["dup_with_calib"] = len(h & calib_hashes)
            res["eval"]["group_overlap"] = len(ev & (set(order) - ev))
    print(json.dumps({k: res[k] for k in ("set", "stats")}), flush=True)
    for s in ("calib", "eval"):
        print(s, json.dumps(res[s]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append")
    ap.add_argument("--generic-tokens", type=int, default=300_000)
    ap.add_argument("--code-tokens", type=int, default=320_000)
    a = ap.parse_args()
    fmt = Fmt()
    man_p = ROOT / "data/calib/manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    for s in a.only or ["companion", "primer", "code", "generic"]:
        t0 = time.time()
        if s == "companion":
            g, st = companion_groups()
        elif s == "primer":
            g, st = primer_groups()
        elif s == "code":
            g, st = code_groups()
            st["groups_available"] = len(g)
            g = budget(g, fmt, a.code_tokens)
        else:
            g, st = generic_groups(fmt, a.generic_tokens)
        r = split_and_write(s, g, fmt, st)
        r["built"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        r["secs"] = round(time.time() - t0)
        man[s] = r
    man["_format"] = {"template": "data/gemma4_chat_template.jinja (from the stock QAT GGUF)",
                      "tokenizer": "google/gemma-4-26B-A4B-it tokenizer.json",
                      "split": f"every {EVAL_EVERY}th group held out", "calib_max_tok": CALIB_MAX_TOK,
                      "eval_max_tok": EVAL_MAX_TOK}
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

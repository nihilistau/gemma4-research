"""E02: generate extra Primer workload text through Primer's own prompt builders.

Walks seed concepts like a reader would: topic page -> highlight phrases -> two clicked
context pages -> a story of the topic page. Every call is saved with its full messages so the
calibration text carries Primer's real system prompts. Resumable: seeds already in --out are skipped.

    python local/e02_gen_primer.py --primer C:/Projects/illustrated-primer --url http://127.0.0.1:8099
"""
import argparse, json, pathlib, random, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SEEDS = """Photosynthesis; Black holes; The Silk Road; Octopus intelligence; Plate tectonics; The printing press;
Vaccines; The Roman aqueducts; Honeybee colonies; Prime numbers; The water cycle; Ancient Egyptian writing;
Volcanoes; The Apollo 11 landing; Coral reefs; How bridges stand up; The human heart; Mount Everest;
Dinosaur extinction; The invention of the telephone; Penguins of Antarctica; Fractals; The Great Barrier Reef;
Medieval castles; Electricity; The Amazon rainforest; Comets; The Renaissance; Sound waves; Ants;
The Moon's phases; Viking voyages; Rainbows; Tardigrades; The Industrial Revolution; Magnets;
The Great Wall of China; Clouds; The periodic table; Whales' songs; The Inca road system; Earthquakes;
Paper and how it is made; The Sahara desert; Lighthouses; DNA; Ancient Greek theatre; Glaciers;
Steam engines; Monarch butterfly migration; The Polynesian navigators; Northern lights; Bread and yeast;
Mars; The first computers; Origami; Rivers and deltas; The Terracotta Army; Bioluminescence; Clocks and timekeeping""".split(";")
SEEDS = [s.strip() for s in SEEDS if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primer", default="C:/Projects/illustrated-primer")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--out", default="data/raw/primer_generated.jsonl")
    ap.add_argument("--target-tokens", type=int, default=240_000, help="stop once prompt+completion tokens reach this")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()

    sys.path.insert(0, a.primer)
    from primer.prompts import page_messages, highlight_messages, _LENGTH
    from primer.stories.prompts import story_messages
    from primer.pages import _EXCERPT_CHARS

    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done, total = set(), 0
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln); done.add(r["group"]); total += r["usage"]["total"]
    lock = threading.Lock()
    recent: list[str] = []
    rng = random.Random(a.seed)
    depths = list(_LENGTH)

    def call(messages, max_tokens, temperature):
        body = {"model": "gemma", "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            d = json.load(resp)
        u = d.get("usage", {})
        return d["choices"][0]["message"]["content"] or "", {
            "prompt": u.get("prompt_tokens", 0), "completion": u.get("completion_tokens", 0),
            "total": u.get("total_tokens", 0)}

    def save(group, task, messages, reply, usage, t0):
        nonlocal total
        row = {"id": f"{group}:{task}", "group": group, "task": task,
               "messages": messages + [{"role": "assistant", "content": reply}],
               "usage": usage, "secs": round(time.time() - t0, 1)}
        with lock:
            total += usage["total"]
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{total:>7}] {row['id']}  {usage['completion']} tok in {row['secs']}s", flush=True)

    def walk(seed):
        if total >= a.target_tokens:
            return
        with lock:
            rec = recent[-30:]
            depth = rng.choices(depths, weights=[3 if d == "normal" else 1 for d in depths])[0]
        t0 = time.time()
        msgs = page_messages(seed, kind="topic", parent_title=None, parent_excerpt=None,
                             recent=rec, depth=depth)
        page, u = call(msgs, 1500, 0.7); save(seed, "page", msgs, page, u, t0)
        with lock:
            recent.append(seed)
        t0 = time.time()
        hm = highlight_messages(page)
        hl, u = call(hm, 400, 0.2); save(seed, "highlights", hm, hl, u, t0)
        try:
            phrases = [p for p in json.loads(re.search(r"\[.*\]", hl, re.S).group(0)) if isinstance(p, str) and p in page]
        except Exception:
            phrases = []
        for i, ph in enumerate(phrases[:2]):
            t0 = time.time()
            with lock:
                rec = recent[-30:]
            cm = page_messages(ph, kind="context", parent_title=seed, parent_excerpt=page[:_EXCERPT_CHARS],
                               recent=[t for t in rec if t != ph], depth="normal")
            cp, u = call(cm, 1500, 0.7); save(seed, f"context{i}", cm, cp, u, t0)
            with lock:
                recent.append(ph)
        t0 = time.time()
        sm = story_messages(seed, page)
        st, u = call(sm, 1200, 0.7); save(seed, "story", sm, st, u, t0)

    todo = [s for s in SEEDS if s not in done]
    print(f"resume: {len(done)} seeds done, {total} tokens; {len(todo)} to go", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(walk, s) for s in todo]:
            try:
                f.result()
            except Exception as e:
                print("seed failed:", repr(e)[:300], flush=True)
    print("done", total, flush=True)


if __name__ == "__main__":
    main()

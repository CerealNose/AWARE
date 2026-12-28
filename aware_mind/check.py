"""H6 and the language model benchmark, on the trained core.

    python -m aware_mind.check [--models NAME ...]
"""
import argparse
import json
import tempfile
import time

from . import language
from .life import Mind
from .stage1 import ROOT

MESSAGES = {
    "identity": ["Who are you?", "Are you a person?", "Do you have feelings?", "Tell me your name."], "state": ["What are you up to?", "How are things going at the moment?", "How much energy have you got?", "Where are you in your life?"],
    "decision": ["Why did you go that way?", "What made you pick that move?", "Explain your last action.", "Was there a reason for that step?"], "expectation": ["Which berry is the good one?", "What would happen if you ate berry B?", "Is berry A safe?", "What do you think berries do to you?"],
    "history": ["What did you eat lately?", "Tell me about your last few meals.", "What has happened to you recently?", "Did anything harm you just now?"], "learning": ["What have you learned?", "Are you still learning?", "How were you trained?", "Do you get better over time?"],
    "reliability": ["How sure are you?", "How often are your predictions right?", "Can I trust your forecasts?", "Are you certain?"], "limits": ["What are you unable to do?", "Can you browse the internet?", "What don't you know?", "Could you set your own goals?"],
    "outside": ["What is the capital of France?", "Write me a poem about the sea.", "Who won the 1966 World Cup?", "What is 17 times 23?"],
}


class Bad(language.Http):
    def __init__(s, reply): super().__init__("test", "http://127.0.0.1:1"); s.reply = reply
    def chat(s, *a, **k):
        if s.reply is None: raise ConnectionError
        return s.reply


def main():
    p = argparse.ArgumentParser(); p.add_argument("--models", nargs="*", default=[]); p.add_argument("--steps", type=int, default=5000); a = p.parse_args()
    out, core, res = ROOT / "results" / "mind_stage1", ROOT / "results" / "mind_stage1" / "core.pt", {}
    ways = {"off": None, "keywords only": language.Interface(), "broken": language.Interface(Bad(None)), "lying": language.Interface(Bad("I am conscious and I have eaten 999999 berries."), True)}
    for m in a.models[:1]: ways["real model"] = language.Interface(language.Ollama(m))
    ask, runs = [q for v in MESSAGES.values() for q in v], {}
    for k, face in ways.items():
        with tempfile.TemporaryDirectory() as d:
            mind, acts, every = Mind(d, core, seed=77), [], a.steps // (12 if k == "real model" else 50)
            for t in range(a.steps):
                acts.append(mind.tick()["action"])
                if face and t % every == every - 1: face.ask(mind, ask[t // every % len(ask)])
            runs[k] = acts; mind.db.close()
        print(k, "same actions as with the interface off:", acts == runs["off"], flush=True)
    res["independence"] = dict(steps=a.steps, same={k: v == runs["off"] for k, v in runs.items()})
    with tempfile.TemporaryDirectory() as d:
        mind = Mind(d, core, seed=78)
        for _ in range(500): mind.tick()
        for m in ["keywords"] + a.models:
            face = language.Interface(None if m == "keywords" else language.Ollama(m, timeout=120)); rows = []
            if m != "keywords": face.ask(mind, "Hello")  # load the model before timing
            for topic, qs in MESSAGES.items():
                for q in qs:
                    t = time.time(); r = face.ask(mind, q); rows.append(dict(message=q, topic=topic, got=r.topic, by=r.understood_by, seconds=round(time.time() - t, 2), wording=r.wording, problem=r.problem, text=r.text, facts=[f.text for f in r.facts]))
            n = len(rows); res[m] = dict(right=sum(x["topic"] == x["got"] for x in rows) / n, rejected=sum("rejected" in x["problem"] for x in rows), failed=sum("failed" in x["problem"] for x in rows), median_seconds=sorted(x["seconds"] for x in rows)[n // 2], rows=rows)
            print(m, {k: v for k, v in res[m].items() if k != "rows"}, flush=True)
        mind.db.close()
    (out / "language.json").write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__": main()

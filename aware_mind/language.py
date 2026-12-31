"""The replaceable language interface. It turns a message into a request, and AWARE's own facts into sentences. It holds no knowledge.

    message -> topic (a language model, or keywords) -> facts from the Mind -> sentences (a language model, or the facts as they are)

A language model never sees the core and cannot change it. Its sentences are checked against the facts, and the facts are always kept
beside the reply.
"""
import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass, field

TOPICS = {
    "identity": "who or what AWARE is", "state": "what AWARE is doing or how it is now", "decision": "why it made its last choice", "expectation": "what it expects from the berries, or what it knows about them",
    "history": "what has happened to it recently", "learning": "what it has learned", "reliability": "how certain or accurate it is", "limits": "what it cannot do or does not know", "outside": "anything else, including general knowledge",
}
WORDS = [("identity", r"who are you|what are you|your name|identity|conscious|sentient|alive|feel"), ("decision", r"\bwhy\b|decid|decision|choose|chose"), ("reliability", r"certain|sure|confiden|accura|reliab"),
         ("expectation", r"berr|expect|which (one|kind)|good to eat|food"), ("learning", r"learn"), ("history", r"happen|recent|history|remember|today|ate|eaten"), ("limits", r"limit|can'?t|cannot|unable|don'?t know|can you"), ("state", r"doing|status|how are you|where are you|energy|\bnow\b")]


@dataclass
class Fact:
    text: str
    source: str  # observed, predicted, measured, built in


@dataclass
class Reply:
    topic: str
    known: bool
    facts: list = field(default_factory=list)
    text: str = ""
    wording: str = "AWARE's facts, unedited"
    understood_by: str = "keywords"
    outside_help: str = ""  # an answer from a language model, never counted as AWARE's
    outside_source: str = ""
    problem: str = ""

    def as_dict(s): return asdict(s)


def visit_fact(mind):
    """Where an agent with places is now, and what it started the visit from."""
    h = mind.visits.here
    start = ("I started it with nothing remembered.", "I started it from the meals I had at this place.", "I started it from what I ate at other places in this region.")[h["route"]]
    return Fact(f"This visit is to place {h['place'] + 1} in region {h['region'] + 1}, {'where I have been before' if h['returned'] else 'which is new to me'}. {start}", "observed")


def facts(mind, topic):
    """Everything AWARE can truthfully say about a topic."""
    F, L, r = Fact, mind.last, mind.recent()
    if topic == "identity":
        return [F(f"I am {mind.identity['name']}, a small learning agent with {mind.core.parameters_count():,} adjustable weights. I am not a language model.", "built in"), F(f"I have lived {mind.steps:,} steps in {mind.lives:,} lives since {mind.identity['born'][:10]}.", "observed"),
                F("I was not built to have feelings or consciousness, and nothing I report is evidence of them.", "built in")]
    if topic == "state":
        if not L: return [F("I have not taken a step since I was started.", "observed")]
        now = [F(f"I am at step {L['moment']} of life {L['life']}, looking for berries in my valley.", "observed"), F(f"In my last {r['steps']} steps I ate {r['meals']} berries and my energy changed by {r['energy']:+.1f}.", "observed")]
        return now + ([visit_fact(mind)] if mind.visits else [])
    if topic == "decision":
        if not L: return []
        i = ("up", "down", "left", "right", "stay").index(L["action"])
        o = L["outcomes"][i]
        out = [F(f"My last action was '{L['action']}'. I gave it a {L['chances'][i]:.0%} chance among five actions.", "observed"), F(f"Before acting I put being fed at {o[2]:.0%}, being harmed at {o[0]:.0%}, and nothing happening at {o[1]:.0%}.", "predicted")]
        return out + [F(f"What happened: {'I ate ' + L['ate'] + ' and my energy changed by ' + format(L['energy'], '+.1f') if L['ate'] else 'I ate nothing'}.", "observed"), F("These are the numbers behind the choice. I cannot give a reason beyond them.", "built in")]
    if topic == "expectation":
        if not L: return []
        a, b = L["expect"]
        best = "berry A" if a > b else "berry B"
        lead = f"Right now I expect {best} to feed me more often." if abs(a - b) >= .1 else "Right now I have no clear expectation about which berry feeds me."
        return [F(f"{lead} If I ate berry A I put the chance of being fed at {a:.0%}, and for berry B at {b:.0%}.", "predicted"), F("Which berry is good stays the same while I am at one place, but the next place may differ." if mind.visits else "This can change without warning in my valley, so I may be wrong just after a change.", "built in")]
    if topic == "history":
        m = mind.meals()
        if not m: return [F("I have not eaten anything yet.", "observed")]
        meals = [F("My latest meals, newest first: " + ", ".join(f"{k} at step {s} ({'fed' if e > 0 else 'harmed'})" for s, k, e in m[:5]) + ".", "observed")]
        return meals + ([visit_fact(mind)] if mind.visits else [])
    if topic == "learning":
        t, k = mind.training, mind.totals()
        held = "I hold that in my current state, and a separate store keeps what I ate, by place and region, for later visits." if mind.visits else "I hold that only in my current state."
        return [F(f"My weights were trained on {t.get('steps', 0):,} steps before this life began. They do not change now.", "measured"), F("What I still learn in each life is which berry is good. " + held, "built in"), F(f"Since birth I have eaten {k['meals']} berries: {k['fed']} fed me and {k['harmed']} harmed me.", "observed")]
    if topic == "reliability":
        if not r["meals"]: return [F("I have too few meals to judge my predictions.", "observed")]
        return [F(f"Over my last {r['steps']} steps I foresaw {r['cells']:.0%} of the cells in my next view correctly.", "measured"), F(f"I called the outcome correctly for {r['outcomes_right']} of my last {r['meals']} meals.", "measured"), F("I am never certain.", "built in")]
    if topic == "limits":
        v = mind.visits
        cannot = F(f"I cannot read, use the internet, {'' if v else 'recall past lives, '}set my own goals or learn from this conversation. Those abilities are not built.", "built in")
        out = [F("I know only my valley: walls, two kinds of berry, my own moves and their outcomes.", "built in")]
        if v: out.append(F("I keep what I ate at each place I visit, and use it to start a later visit there or at another place in the same region. I keep nothing else of past lives." if v.on else "My memory of past visits is switched off, so I start each visit with nothing remembered.", "built in"))
        return out + [cannot]
    return []


# --- language models, all optional
class Plain:
    name, local = "none", True
    def chat(s, system, user, as_json=False): raise RuntimeError("no language model is connected")


class Http:
    def __init__(s, model, url, key_variable="", timeout=60): s.model, s.url, s.key_variable, s.timeout = model, url.rstrip("/"), key_variable, timeout
    def _post(s, path, body, headers=None):
        q = urllib.request.Request(s.url + path, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(q, timeout=s.timeout) as r: return json.loads(r.read())
    def _key(s):
        """Keys are read from an environment variable when needed. They are never stored, shown or logged."""
        k = os.environ.get(s.key_variable, "") if s.key_variable else ""
        if s.key_variable and not k: raise RuntimeError(f"environment variable {s.key_variable} is not set")
        return k
    @property
    def local(s): return bool(re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:|/|$)", s.url)) and "cloud" not in s.model
    @property
    def name(s): return s.model


class Ollama(Http):
    def __init__(s, model, url="http://127.0.0.1:11434", **k): super().__init__(model, url, **k)
    def chat(s, system, user, as_json=False):
        b = dict(model=s.model, stream=False, think=False, options=dict(temperature=0, num_predict=220), messages=[dict(role="system", content=system), dict(role="user", content=user)])
        if as_json: b["format"] = "json"
        return s._post("/api/chat", b)["message"]["content"]
    def models(s):
        with urllib.request.urlopen(s.url + "/api/tags", timeout=4) as r: return [m["name"] for m in json.loads(r.read())["models"]]


class OpenAICompatible(Http):
    """OpenAI, llama.cpp's server, LM Studio and others with the same interface."""
    def chat(s, system, user, as_json=False):
        k = s._key()
        return s._post("/v1/chat/completions", dict(model=s.model, temperature=0, messages=[dict(role="system", content=system), dict(role="user", content=user)]), {"Authorization": "Bearer " + k} if k else {})["choices"][0]["message"]["content"]


class Anthropic(Http):
    def __init__(s, model, url="https://api.anthropic.com", key_variable="ANTHROPIC_API_KEY", **k): super().__init__(model, url, key_variable, **k)
    def chat(s, system, user, as_json=False):
        r = s._post("/v1/messages", dict(model=s.model, max_tokens=300, system=system, messages=[dict(role="user", content=user)]), {"x-api-key": s._key(), "anthropic-version": "2023-06-01"})
        return "".join(x.get("text", "") for x in r["content"])


BACKENDS = {"none": Plain, "Ollama": Ollama, "OpenAI-compatible": OpenAICompatible, "Anthropic": Anthropic}
SORT = "Sort the message into exactly one topic. Reply with JSON only: {\"topic\": \"...\"}. Topics:\n" + "\n".join(f"- {k}: {v}" for k, v in TOPICS.items())
SAY = ("Rewrite the facts below as one short, natural reply in the first person. Use only these facts. Keep every number exactly as written. Add nothing: no feelings, no opinions, no extra knowledge. If the message asks for something the facts do not cover, say you do not know.")
CLAIMS = re.compile(r"\b(i(?:'m| am) (?:conscious|sentient|alive|happy|sad|excited|curious|hungry|glad)|i feel|i love|i enjoy|i want)\b", re.I)


def numbers(t): return {x.replace(",", "").lstrip("+").rstrip(".") for x in re.findall(r"[-+]?\d[\d,]*\.?\d*", t)}


def check(text, given):
    """Why a language model's wording may not be used, or ''. It catches invented numbers and claims of feeling; it cannot catch every distortion."""
    plain = " ".join(f.text for f in given)
    if not text.strip(): return "empty reply"
    if len(text) > 3 * len(plain) + 200: return "far longer than the facts"
    extra = numbers(text) - numbers(plain) - {x.lstrip("-") for x in numbers(plain)}
    if extra: return "numbers that are not in the facts: " + ", ".join(sorted(extra))
    if CLAIMS.search(text): return "a claim of feeling or awareness"
    return ""


class Interface:
    def __init__(s, model=None, outside_help=False): s.model, s.outside_help = model or Plain(), outside_help

    def topic(s, message):
        if not isinstance(s.model, Plain):
            try:
                t = json.loads(re.search(r"\{.*\}", s.model.chat(SORT, message, True), re.S)[0])["topic"]
                if t in TOPICS: return t, s.model.name, ""
                return s._keywords(message), "keywords", f"{s.model.name} named an unknown topic"
            except Exception as e: return s._keywords(message), "keywords", f"{s.model.name} failed: {type(e).__name__}"
        return s._keywords(message), "keywords", ""

    @staticmethod
    def _keywords(m):
        for t, w in WORDS:
            if re.search(w, m.lower()): return t
        return "outside"

    def ask(s, mind, message):
        topic, by, problem = s.topic(message)
        return s.word(message, topic, facts(mind, topic), by, problem)

    def word(s, message, topic, f, by="keywords", problem=""):
        """Put facts already read from the Mind into a reply. It has no access to the Mind."""
        a = Reply(topic, bool(f), f, understood_by=by, problem=problem)
        if not f:
            a.text = "I don't know. Nothing I have experienced covers that."
            if s.outside_help and not isinstance(s.model, Plain):
                try: a.outside_help, a.outside_source = s.model.chat("Answer briefly and factually.", message).strip(), s.model.name
                except Exception as e: a.problem = f"{s.model.name} failed: {type(e).__name__}"
            return a
        a.text = " ".join(x.text for x in f)
        if not isinstance(s.model, Plain):
            try:
                t = s.model.chat(SAY, f"Message: {message}\nFacts:\n" + "\n".join("- " + x.text for x in f)).strip()
                bad = check(t, f)
                if bad: a.problem = f"wording from {s.model.name} rejected: {bad}"
                else: a.text, a.wording = t, f"worded by {s.model.name} from AWARE's facts"
            except Exception as e: a.problem = f"{s.model.name} failed: {type(e).__name__}"
        return a

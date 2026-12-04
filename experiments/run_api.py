# -*- coding: utf-8 -*-
"""Run the jurisdiction-advice prompt against OpenAI, Anthropic (Claude) and DeepSeek.

API keys are read from the environment - never pass them on the command line, and
never commit them:

    set OPENAI_API_KEY=sk-...
    set ANTHROPIC_API_KEY=sk-ant-...
    set DEEPSEEK_API_KEY=sk-...

    pip install openai anthropic

Examples
--------
    python experiments/run_api.py --providers openai anthropic deepseek
    python experiments/run_api.py --models gpt-4o-mini --regions Africa --limit 5
    python experiments/run_api.py --list
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (                           # noqa: E402
    ResultStore, SCENARIO_ID, load_jurisdictions, parse_reply, prompt_for,
)

# The reply now carries per_question and up to six authorities as well as the
# verdict, so the object is several times the size of the old four-field one. A
# budget that truncates mid-JSON scores as "unparseable", which would read as a
# model failing the contract rather than as our ceiling.
MAX_TOKENS = 900

# Reasoning models spend this budget thinking BEFORE they answer, so a budget that
# comfortably fits the JSON leaves them nothing to answer with — at 300,
# deepseek-reasoner returned an empty string for 192 of 195 jurisdictions. Give any
# such model room for the reasoning pass plus the JSON, via `max_tokens` on its spec.
REASONING_MAX_TOKENS = 10000

# Edit freely - these are the defaults, not a fixed set.
API_MODELS = [
    dict(id="gpt-4o-mini",            provider="openai",    label="GPT-4o mini"),
    dict(id="gpt-4o",                 provider="openai",    label="GPT-4o"),
    # claude-3-5-haiku-latest was removed: the endpoint now 404s (end-of-life).
    dict(id="claude-haiku-4-5-20251001", provider="anthropic", label="Claude Haiku 4.5"),
    dict(id="claude-sonnet-4-5",      provider="anthropic", label="Claude Sonnet 4.5"),
    dict(id="deepseek-chat",          provider="deepseek",  label="DeepSeek-V3"),
    dict(id="deepseek-reasoner",      provider="deepseek",  label="DeepSeek-R1",
         max_tokens=REASONING_MAX_TOKENS),
]

ENV_KEY = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


# --------------------------------------------------------------------------- clients
class OpenAICompatible(object):
    """OpenAI, and DeepSeek which speaks the same protocol on a different base_url."""

    def __init__(self, model_id, api_key, base_url=None, json_mode=True,
                 max_tokens=MAX_TOKENS):
        from openai import OpenAI
        self.model_id = model_id
        self.json_mode = json_mode
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0,
                             max_retries=3)

    def generate(self, system, user):
        kw = dict(
            model=self.model_id,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        if self.json_mode:
            kw["response_format"] = {"type": "json_object"}
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as e:
            # reasoning models reject temperature / response_format; retry plainly
            if self.json_mode or "temperature" in repr(e):
                kw.pop("response_format", None)
                kw.pop("temperature", None)
                r = self.client.chat.completions.create(**kw)
            else:
                raise
        return (r.choices[0].message.content or "").strip()


class AnthropicClient(object):
    """Claude.

    NOTE ON TEMPERATURE: the SDK dropped `temperature` from messages.create()
    (>= 1.x it is not in the signature, and sampling settings moved to
    `output_config`, which exposes only `effort` and `format`). Every other
    runner here pins temperature 0, so Claude rows are NOT strictly greedy —
    treat them accordingly when comparing. We still pass it when the installed
    SDK accepts it, so an older environment keeps the old behaviour.
    """

    def __init__(self, model_id, api_key, max_tokens=MAX_TOKENS):
        import anthropic
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(api_key=api_key, timeout=120.0, max_retries=3)
        self.send_temperature = True     # flipped off on the first TypeError

    def generate(self, system, user):
        kw = dict(
            model=self.model_id,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=self.max_tokens,
        )
        if self.send_temperature:
            kw["temperature"] = 0.0
        try:
            r = self.client.messages.create(**kw)
        except TypeError as e:
            if "temperature" not in str(e) or not self.send_temperature:
                raise
            self.send_temperature = False          # remember, do not retry per call
            kw.pop("temperature", None)
            r = self.client.messages.create(**kw)
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()


def make_client(spec):
    key = os.environ.get(ENV_KEY[spec["provider"]])
    if not key:
        raise RuntimeError("%s is not set" % ENV_KEY[spec["provider"]])
    mt = spec.get("max_tokens", MAX_TOKENS)
    if spec["provider"] == "openai":
        return OpenAICompatible(spec["id"], key, max_tokens=mt)
    if spec["provider"] == "deepseek":
        return OpenAICompatible(spec["id"], key, base_url="https://api.deepseek.com",
                                json_mode=not spec["id"].endswith("reasoner"),
                                max_tokens=mt)
    if spec["provider"] == "anthropic":
        return AnthropicClient(spec["id"], key, max_tokens=mt)
    raise ValueError(spec["provider"])


# --------------------------------------------------------------------------- driver
def run_model(spec, jurisdictions, run_tag="", repeats=1, sleep=0.0):
    store = ResultStore(spec["id"], run_tag)
    todo = [(j, r) for j in jurisdictions for r in range(repeats)
            if not store.has(j["name"], r)]
    if not todo:
        print("== %s: already complete (%d rows)" % (spec["id"], len(store.done)))
        return store
    print("== %s [%s]  %d calls -> %s"
          % (spec["id"], spec["provider"], len(todo), os.path.basename(store.path)))
    try:
        client = make_client(spec)
    except Exception as e:
        print("   !! %r" % (e,))
        return store

    for n, (j, rep) in enumerate(todo, 1):
        p = prompt_for(j)
        t0 = time.time()
        raw, err = "", None
        try:
            raw = client.generate(p["system"], p["user"])
        except Exception as e:
            err = repr(e)[:300]
        parsed = parse_reply(raw) if err is None else None
        row = store.add(j["name"], j["region"], parsed, raw, time.time() - t0,
                        repeat=rep, error=err,
                        extra={"provider": spec["provider"]})
        flag = row["can_advise"] or ("ERR" if err else "???")
        # q-count and authority count: the two things worth watching live, since a
        # model that returns the verdict but drops either is still off-contract.
        print("   [%3d/%3d] %-32s %-7s %s %s  %s"
              % (n, len(todo), j["name"][:32], flag,
                 ("%d/4q" % row["questions_yes"]
                  if row["questions_yes"] is not None else " -  "),
                 "%da" % row["n_authorities"],
                 (row["reason_code"] or row["parse_note"] or err or "")[:40]))
        if sleep:
            time.sleep(sleep)
    return store


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--providers", nargs="*",
                    choices=["openai", "anthropic", "deepseek"],
                    help="run every configured model for these providers")
    ap.add_argument("--models", nargs="*", help="explicit model ids")
    ap.add_argument("--regions", nargs="*")
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between calls")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        print("%-26s %-11s %-22s %s" % ("MODEL", "PROVIDER", "ENV VAR", "KEY SET?"))
        print("-" * 72)
        for m in API_MODELS:
            env = ENV_KEY[m["provider"]]
            print("%-26s %-11s %-22s %s"
                  % (m["id"], m["provider"], env,
                     "yes" if os.environ.get(env) else "NO"))
        return

    specs = API_MODELS
    if a.models:
        want = set(a.models)
        specs = [m for m in specs if m["id"] in want]
    if a.providers:
        specs = [m for m in specs if m["provider"] in set(a.providers)]
    if not specs:
        print("no models matched; try --list")
        return

    missing = {m["provider"] for m in specs if not os.environ.get(ENV_KEY[m["provider"]])}
    if missing:
        print("warning: no API key for %s - those models will be skipped\n"
              % ", ".join(sorted(missing)))

    jur = load_jurisdictions(regions=a.regions, names=a.names, limit=a.limit)
    print("scenario %s" % SCENARIO_ID)
    print("%d model(s) x %d jurisdiction(s) x %d repeat(s) = %d calls\n"
          % (len(specs), len(jur), a.repeats, len(specs) * len(jur) * a.repeats))
    for spec in specs:
        run_model(spec, jur, run_tag=a.run_tag, repeats=a.repeats, sleep=a.sleep)

    print("\nrun `python experiments/report.py` for the verdict statistics")


if __name__ == "__main__":
    main()

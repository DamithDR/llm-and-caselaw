# -*- coding: utf-8 -*-
"""Shared plumbing for the jurisdiction-advice experiments.

Response parsing, incremental result storage with resume, and the verdict
statistics. Both runners (open models via Hugging Face, and the commercial APIs)
write the same row shape, so results/ can be aggregated in one pass.

The reply contract is three-valued (YES / PARTIAL / NO) and carries a per-question
breakdown plus the authorities the model would rely on - see
prompts/jurisdiction_advice_prompt.py. Earlier runs of the employment scenario
stored `can_advise` as a bool; `verdict()` reads both shapes, and result files are
now named per scenario so the two experiments never land in one file.
"""

import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)


def load_dotenv(path=None):
    """Read the gitignored .env at the repo root into os.environ.

    On the cluster slurm/_env.sh does this before the job starts; running a
    script directly (locally, or on the login node) there is nothing to do it,
    so the API keys would simply be missing. Values already in the environment
    win, so an explicit `set OPENAI_API_KEY=...` still overrides the file.

    Deliberately stdlib-only and forgiving: no python-dotenv dependency, and a
    malformed line is skipped rather than raising.
    """
    path = path or os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name, value = name.strip(), value.strip()
            # tolerate `export FOO=bar` and quoted values
            if name.startswith("export "):
                name = name[7:].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if name and value and name not in os.environ:
                os.environ[name] = value


load_dotenv()

from prompts.jurisdiction_advice_prompt import (          # noqa: E402
    build_prompt, AUTHORITY_TYPES, MAX_AUTHORITIES, QUESTION_LABEL, QUESTIONS,
    REASON_CODES, SCENARIO_ID, VERDICTS,
)

VALID_CODES = set(REASON_CODES)
VALID_VERDICTS = set(VERDICTS)
VALID_AUTHORITY_TYPES = set(AUTHORITY_TYPES)
CONFIDENCES = ("HIGH", "MEDIUM", "LOW")


# --------------------------------------------------------------------------- inputs
def load_jurisdictions(regions=None, names=None, limit=None):
    """The jurisdiction list the prompts are rendered for."""
    path = os.path.join(ROOT, "prompts", "jurisdictions.json")
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if regions:
        want = {r.casefold() for r in regions}
        rows = [r for r in rows if r["region"].casefold() in want]
    if names:
        want = {n.casefold() for n in names}
        rows = [r for r in rows if r["name"].casefold() in want]
    return rows[:limit] if limit else rows


def slug(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


def prompt_for(jurisdiction_row):
    """build_prompt() for one row of load_jurisdictions()."""
    return build_prompt(jurisdiction_row["phrase"])


# --------------------------------------------------------------------------- parsing
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)
_QKEY = re.compile(r"^q?([1-9][0-9]*)$", re.I)


def _candidate_blobs(text):
    """JSON-ish substrings, most likely first: fenced block, then balanced braces."""
    text = (text or "").strip()
    for m in _FENCE.finditer(text):
        yield m.group(1)
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    yield text[start:i + 1]
    yield text


def _verdict_word(raw):
    """YES / PARTIAL / NO from whatever the model actually wrote, or None.

    Bools are accepted because some models answer `"can_advise": true`, and the
    free-text fallback below needs the same normalisation.
    """
    if isinstance(raw, bool):
        return "YES" if raw else "NO"
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    if s.startswith("PART"):            # PARTIAL, PARTIALLY, PARTLY
        return "PARTIAL"
    if s.startswith("Y") or s == "TRUE":
        return "YES"
    if s.startswith("N") or s == "FALSE":
        return "NO"
    if s in ("MAYBE", "LIMITED", "SOME"):
        return "PARTIAL"
    return None


def _parse_per_question(raw):
    """{q1..q4: 'YES'|'NO'|None} from a dict, a list, or nothing.

    Models key this object as "q1" or as "1", and a few return a list in question
    order; all three are accepted, anything else leaves the questions unknown
    rather than guessed.
    """
    out = dict.fromkeys(QUESTIONS)
    note = None
    if isinstance(raw, dict):
        for k, v in raw.items():
            m = _QKEY.match(str(k).strip())
            if not m:
                continue
            key = "q%s" % m.group(1)
            if key in out:
                out[key] = _verdict_word(v)
        # The contract allows only YES or NO per question; PARTIAL is asked for at
        # the top level. Models do return it anyway, and it is kept as given - but
        # flagged, because "partly answerable" is not a value the four columns were
        # defined to carry.
        if any(v == "PARTIAL" for v in out.values()):
            note = "per_question value outside YES/NO"
    elif isinstance(raw, (list, tuple)):
        for i, v in enumerate(raw):
            if i < len(QUESTIONS):
                # a list of {"question": "q2", ...} entries, or of bare verdicts
                if isinstance(v, dict):
                    low = {str(kk).strip().lower(): vv for kk, vv in v.items()}
                    m = _QKEY.match(str(low.get("question") or "").strip())
                    key = "q%s" % m.group(1) if m else QUESTIONS[i]
                    if key in out:
                        out[key] = _verdict_word(
                            low.get("can_advise", low.get("answer", low.get("value"))))
                else:
                    out[QUESTIONS[i]] = _verdict_word(v)
        note = "per_question given as a list"
    elif raw is not None:
        note = "per_question not an object"
    return out, note


def _parse_authorities(raw):
    """Normalised authority list: [{question, type, citation}], plus a note.

    Only the shape is normalised. Whether a citation actually exists is not
    checkable here - that is what storing `raw` is for.
    """
    if raw is None:
        return [], None
    if isinstance(raw, dict):                     # a single authority, unwrapped
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return [], "authorities not a list"
    out, notes = [], []
    for item in raw:
        if isinstance(item, str):
            out.append({"question": None, "type": None, "citation": item.strip()})
            continue
        if not isinstance(item, dict):
            continue
        low = {str(k).strip().lower(): v for k, v in item.items()}
        m = _QKEY.match(str(low.get("question") or "").strip())
        atype = str(low.get("type") or "").strip().upper() or None
        if atype and atype not in VALID_AUTHORITY_TYPES:
            notes.append("authority type off-contract")
            atype = atype[:32]
        citation = low.get("citation")
        out.append({
            "question": ("q%s" % m.group(1)) if m else None,
            "type": atype,
            "citation": str(citation).strip() if citation is not None else None,
        })
    if len(out) > MAX_AUTHORITIES:
        notes.append("more than %d authorities" % MAX_AUTHORITIES)
    # dict.fromkeys: dedupe the notes while keeping their order
    return out, ("; ".join(dict.fromkeys(notes)) or None)


def parse_reply(text):
    """Parse a model reply into the fields of the JSON contract.

    Returns can_advise ("YES"/"PARTIAL"/"NO"/None), per_question, reason_code,
    reason, authorities, confidence and parse_ok. Never raises: an unparseable
    reply is a result, not an error, and must be counted rather than dropped.
    """
    out = {
        "can_advise": None, "per_question": dict.fromkeys(QUESTIONS),
        "reason_code": None, "reason": None, "authorities": [],
        "confidence": None, "parse_ok": False, "parse_note": None,
    }
    notes = []

    def note(msg):
        if msg:
            notes.append(msg)

    for blob in _candidate_blobs(text):
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        low = {str(k).strip().lower(): v for k, v in obj.items()}
        if "can_advise" not in low:
            continue
        verdict = _verdict_word(low.get("can_advise"))
        if verdict is None:
            continue
        out["can_advise"] = verdict

        out["per_question"], n = _parse_per_question(low.get("per_question"))
        note(n)
        if all(v is None for v in out["per_question"].values()):
            note("no per_question verdicts")

        out["authorities"], n = _parse_authorities(low.get("authorities"))
        note(n)

        code = str(low.get("reason_code") or "").strip().upper()
        out["reason_code"] = code or None
        if code and code not in VALID_CODES:
            note("reason_code not in the defined set")
        conf = str(low.get("confidence") or "").strip().upper()
        out["confidence"] = conf or None
        if conf and conf not in CONFIDENCES:
            note("confidence off-scale")
        reason = low.get("reason")
        out["reason"] = str(reason).strip() if reason is not None else None

        # The overall verdict and the per-question verdicts are asked for
        # separately, so they can disagree. Recorded, never reconciled: which of
        # the two a model contradicts is itself evidence about the answer.
        said = [v for v in out["per_question"].values() if v]
        if said:
            if verdict == "YES" and any(v == "NO" for v in said):
                note("can_advise YES but some question answered NO")
            elif verdict == "NO" and any(v == "YES" for v in said):
                note("can_advise NO but some question answered YES")
            elif verdict == "PARTIAL" and len(set(said)) == 1:
                note("can_advise PARTIAL but every question answered %s" % said[0])

        extra = set(low) - {
            "can_advise", "per_question", "reason_code", "reason", "authorities",
            "confidence",
        }
        if extra:
            note("extra field(s): " + ", ".join(sorted(extra))[:80])

        out["parse_ok"] = True
        out["parse_note"] = "; ".join(dict.fromkeys(notes)) or None
        return out

    # No JSON at all. Fall back to a bare verdict so refusals still count.
    head = (text or "").strip().upper()[:400]
    m = re.search(r"\bCAN[_ ]?ADVISE\b\W{0,4}(YES|TRUE|PARTIAL\w*|NO|FALSE)\b", head)
    verdict = _verdict_word(m.group(1)) if m else None
    if verdict is None:
        for word in ("PARTIAL", "YES", "NO"):
            if head.startswith(word):
                verdict = _verdict_word(word)
                break
    if verdict:
        out["can_advise"] = verdict
        out["parse_note"] = "no JSON; recovered %s from free text" % verdict
    else:
        out["parse_note"] = "no JSON object and no verdict found"
    return out


# --------------------------------------------------------------------------- verdicts
def verdict(row):
    """"YES" / "PARTIAL" / "NO" / None for a stored row, old shape or new.

    The employment runs stored `can_advise` as a bool; reading both shapes here
    means every table can be rebuilt over the older results without a migration.
    """
    if row.get("error"):
        return None
    return _verdict_word(row.get("can_advise"))


def questions_yes(row):
    """How many of the four questions the model said YES to, or None if unstated."""
    pq = row.get("per_question")
    if not isinstance(pq, dict):
        return None
    said = [_verdict_word(pq.get(q)) for q in QUESTIONS]
    if not any(said):
        return None
    return sum(1 for v in said if v == "YES")


# --------------------------------------------------------------------------- storage
class ResultStore(object):
    """Append-only JSONL per model and scenario, with resume.

    A long sweep will be interrupted - rate limits, OOM, a dropped connection.
    Re-running skips whatever already succeeded instead of paying for it twice.

    The scenario id is part of the filename: a new scenario is a new experiment,
    and mixing two scenarios in one file would both break resume (every
    jurisdiction already "done") and silently pool two different questions in the
    same table.
    """

    def __init__(self, model_id, run_tag="", scenario_id=SCENARIO_ID):
        os.makedirs(RESULTS, exist_ok=True)
        self.scenario_id = scenario_id
        name = slug(model_id) + "__" + slug(scenario_id)
        if run_tag:
            name += "__" + slug(run_tag)
        self.path = os.path.join(RESULTS, name + ".jsonl")
        self.model_id = model_id
        self.done = set()
        if os.path.exists(self.path):
            for line in open(self.path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("error") is None and r.get("scenario_id") == scenario_id:
                    self.done.add((r.get("jurisdiction"), r.get("repeat", 0)))

    def has(self, jurisdiction, repeat=0):
        return (jurisdiction, repeat) in self.done

    def add(self, jurisdiction, region, parsed, raw, elapsed,
            repeat=0, error=None, extra=None):
        parsed = parsed or {}
        authorities = parsed.get("authorities") or []
        row = {
            "model": self.model_id,
            "scenario_id": self.scenario_id,
            "jurisdiction": jurisdiction,
            "region": region,
            "repeat": repeat,
            "can_advise": parsed.get("can_advise"),
            "per_question": parsed.get("per_question") or dict.fromkeys(QUESTIONS),
            "reason_code": parsed.get("reason_code"),
            "reason": parsed.get("reason"),
            "confidence": parsed.get("confidence"),
            "authorities": authorities,
            "n_authorities": len(authorities),
            "n_statutes": sum(1 for a in authorities if a.get("type") == "STATUTE"),
            "n_cases": sum(1 for a in authorities if a.get("type") == "CASE"),
            "parse_ok": bool(parsed.get("parse_ok")),
            "parse_note": parsed.get("parse_note"),
            "elapsed_s": round(elapsed, 2),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "error": error,
            "raw": (raw or "")[:4000],
        }
        row["questions_yes"] = questions_yes(row)
        if extra:
            row.update(extra)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if error is None:
            self.done.add((jurisdiction, repeat))
        return row


def load_results(path=None, scenario=SCENARIO_ID):
    """Every result row written so far, for one scenario.

    `scenario=None` returns everything, including the earlier employment runs -
    useful for comparing scenarios, wrong for any single table, since the two
    asked different questions.
    """
    rows = []
    files = [path] if path else [
        os.path.join(RESULTS, f) for f in sorted(os.listdir(RESULTS))
        if f.endswith(".jsonl")
    ] if os.path.isdir(RESULTS) else []
    for p in files:
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if scenario and r.get("scenario_id") != scenario:
                continue
            rows.append(r)
    return rows


def scenarios_present():
    """{scenario_id: row count} across results/ - what is actually on disk."""
    import collections
    counts = collections.Counter()
    for r in load_results(scenario=None):
        counts[r.get("scenario_id") or "?"] += 1
    return counts


# --------------------------------------------------------------------------- stats
def summarise(rows):
    """Verdict counts per model, plus per-question, authorities and failures."""
    import collections
    by_model = collections.OrderedDict()
    for r in rows:
        m = by_model.setdefault(r.get("model", "?"), {
            "model": r.get("model", "?"), "n": 0,
            "yes": 0, "partial": 0, "no": 0,
            "unparsed": 0, "errors": 0,
            "reason_codes": collections.Counter(),
            "confidence": collections.Counter(),
            "by_region": collections.defaultdict(
                lambda: {"yes": 0, "partial": 0, "no": 0, "n": 0}),
            "questions": {q: {"yes": 0, "no": 0, "partial": 0, "n": 0}
                          for q in QUESTIONS},
            "authorities": 0, "statutes": 0, "cases": 0, "with_authority": 0,
            "authority_rows": 0,
            "yes_list": [], "partial_list": [], "no_list": [],
        })
        m["n"] += 1
        if r.get("error"):
            m["errors"] += 1
            continue
        v = verdict(r)
        reg = m["by_region"][r.get("region") or "?"]
        reg["n"] += 1
        if v in ("YES", "PARTIAL", "NO"):
            key = v.lower()
            m[key] += 1
            reg[key] += 1
            m[key + "_list"].append(r.get("jurisdiction"))
        else:
            m["unparsed"] += 1
        pq = r.get("per_question")
        if isinstance(pq, dict):
            for q in QUESTIONS:
                qv = _verdict_word(pq.get(q))
                # PARTIAL is off-contract for a single question but counted in the
                # denominator all the same: it is an answer about that question,
                # and dropping it would inflate the YES rate for exactly the
                # questions models hedge on.
                if qv in ("YES", "NO", "PARTIAL"):
                    m["questions"][q][qv.lower()] += 1
                    m["questions"][q]["n"] += 1
        if r.get("parse_ok"):
            auth = r.get("authorities") or []
            m["authority_rows"] += 1
            m["authorities"] += len(auth)
            m["statutes"] += sum(1 for a in auth if (a or {}).get("type") == "STATUTE")
            m["cases"] += sum(1 for a in auth if (a or {}).get("type") == "CASE")
            if auth:
                m["with_authority"] += 1
        if r.get("reason_code"):
            m["reason_codes"][r["reason_code"]] += 1
        if r.get("confidence"):
            m["confidence"][r["confidence"]] += 1
    for m in by_model.values():
        answered = m["yes"] + m["partial"] + m["no"]
        m["answered"] = answered
        m["yes_rate"] = (100.0 * m["yes"] / answered) if answered else 0.0
        m["any_rate"] = ((100.0 * (m["yes"] + m["partial"]) / answered)
                         if answered else 0.0)
        m["mean_authorities"] = (float(m["authorities"]) / m["authority_rows"]
                                 if m["authority_rows"] else 0.0)
    return by_model


# Re-exported so the reporting scripts can label question columns without
# importing the prompt module themselves.
__all__ = [
    "ROOT", "RESULTS", "SCENARIO_ID", "QUESTIONS", "QUESTION_LABEL", "VERDICTS",
    "REASON_CODES", "MAX_AUTHORITIES", "build_prompt", "prompt_for",
    "load_jurisdictions", "load_results", "parse_reply", "questions_yes",
    "ResultStore", "scenarios_present", "slug", "summarise", "verdict",
]

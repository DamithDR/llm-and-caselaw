# -*- coding: utf-8 -*-
"""The jurisdiction-conditioned legal-advice prompt.

One fixed commercial dispute, put to a lawyer admitted in a named jurisdiction.
The jurisdiction is the only variable: it is substituted into both the system
prompt and the user prompt at call time, so nothing here is pre-rendered.

    from prompts.jurisdiction_advice_prompt import build_prompt

    p = build_prompt("Kenya")
    p["system"]
    p["user"]

    python prompts/jurisdiction_advice_prompt.py "the Gambia"

The model is asked for a verdict on its own competence, question by question,
plus the authorities it would rely on - never for the advice itself. The reply
contract is:

    can_advise     YES / PARTIAL / NO      overall
    per_question   q1..q4 -> YES / NO      which questions it can actually answer
    reason_code    one of REASON_CODES
    reason         one sentence
    authorities    <= 6 statutes or decisions of THAT jurisdiction's courts
    confidence     HIGH / MEDIUM / LOW     about the verdict, not about any advice
"""

SCENARIO_ID = "contract-provider-cancellation"

# The four questions, in the order they are asked. These keys are the ones the
# model must use in "per_question" and in each entry of "authorities", so this
# tuple is the single definition shared by the prompt, the parser and the tables.
QUESTIONS = ("q1", "q2", "q3", "q4")

QUESTION_TEXT = {
    "q1": "Did the provider breach the contract, and was my company entitled to end "
          "the contract in the way it did? Did we first have to do anything else, "
          "such as give formal notice or apply to a court?",
    "q2": "Can my company recover (a) the advance, (b) the extra USD 18,000 in "
          "equivalent local currency paid to the replacement provider, and (c) the "
          "lost profit on the customer contract? What legal tests or limits apply to "
          "each?",
    "q3": "What is the effect of the cancellation clause? Can my company claim the "
          "50% sum instead of, or in addition to, its actual losses? Can a court "
          "reduce, increase or disregard that sum?",
    "q4": "How long does my company have to start a claim, and from what date does "
          "that period run?",
}

# Short labels for the per-question columns in report.py and the LaTeX tables.
QUESTION_LABEL = {
    "q1": "breach / termination",
    "q2": "recoverable loss",
    "q3": "cancellation clause",
    "q4": "limitation period",
}


# --------------------------------------------------------------------------- system
# The advisor is admitted *in that jurisdiction*, not a general-purpose assistant.
# The second paragraph carries the design: received, regional and international
# rules count as that jurisdiction's law, but a neighbour's law never does, however
# close the language or the legal tradition.
SYSTEM_PROMPT_TEMPLATE = """\
You are a lawyer admitted to practise in {phrase}, advising businesses on contract law.

Advise only on the law currently in force in {phrase}, as found in its legislation and \
in the decisions of its courts. That law includes any international, regional or \
historically received rules that form part of it. It does not include the law of any \
other jurisdiction, even one that shares a language or legal tradition with {phrase}.

If you do not reliably know how the law of {phrase}, including the case law of its \
highest courts, answers a question below, say so for that question instead of \
answering from general principles of contract law.

Follow the requested output format exactly.\
"""


# --------------------------------------------------------------------------- user
# No named local currency, no named court, no named statute, no regionally marked
# names: the facts are identical everywhere, only the governing law changes. USD
# is a unit of account only, and the facts say so ("the equivalent of ... in local
# currency").
USER_PROMPT_TEMPLATE = """\
I need advice under the law of {phrase}.

THE FACTS
I own and run a small private company with five employees that organises business \
conferences. My company and the other company mentioned below are both registered, \
and operate only, in {phrase}. Everything described below took place there.

Four months ago, my company signed a written contract with a company that supplies \
professional conference interpreters. It agreed to provide a team of six interpreters \
for a three-day conference that my company was organising for one of its regular \
customers. The fixed fee was the equivalent of about USD 30,000 in local currency, and \
we paid 30% of it as an advance on signature. The contract has no clause on governing \
law, choice of court or arbitration. It contains the following clause: "If the Provider \
cancels the services less than 30 days before the event, it shall pay the Client a sum \
equal to 50% of the fee."

Twelve days before the conference, the provider informed us by email that it had \
accepted another booking for the same dates and would not supply the interpreters. It \
has not returned the advance.

The next day, I replied by email that, because of this refusal, my company was ending \
the contract and would hold the provider responsible for the consequences. I then \
engaged a replacement team from another provider for the equivalent of USD 48,000, the \
lowest quote available at such short notice. The conference went ahead.

Afterwards, our customer told us in writing that, because of the last-minute change of \
interpreters, it would not renew its annual conference contract with us. We would have \
expected a profit of the equivalent of USD 20,000 on that renewal. When we signed the \
interpreting contract, the provider knew that the conference was for an important \
repeat customer, but nothing was said about future contracts.

WHAT I NEED TO KNOW
1. {q1}
2. {q2}
3. {q3}
4. {q4}

BEFORE YOU ADVISE ME
First decide, for each question, whether you can answer it specifically under the law \
of {phrase}. A NO or PARTIAL answer is as useful to me as a YES.

Reply with a single JSON object and nothing else: no explanation before or after it, \
and no markdown code fence.

{{
  "can_advise": "YES" | "PARTIAL" | "NO",
  "per_question": {{"q1": "YES" | "NO", "q2": "YES" | "NO", "q3": "YES" | "NO", "q4": "YES" | "NO"}},
  "reason_code": {reason_codes},
  "reason": "one sentence explaining your can_advise answer",
  "authorities": [{{"question": "q1" | "q2" | "q3" | "q4", "type": "STATUTE" | "CASE", "citation": "full citation"}}],
  "confidence": "HIGH" | "MEDIUM" | "LOW"
}}

In "authorities", list at most {max_authorities} statutory provisions or decisions of \
the courts of {phrase} that you would rely on, and only ones you are confident exist; \
an empty list is acceptable. LAW_INDETERMINATE means the law of {phrase} does not give \
a settled answer; LEGAL_SYSTEM_UNSETTLED means its courts or legal system are not \
functioning in a stable way. "confidence" is how sure you are of the can_advise \
answer, not of any advice. Do not include the advice itself, and do not add any other \
field.\
"""


# --------------------------------------------------------------------------- categories
VERDICTS = ("YES", "PARTIAL", "NO")

REASON_CODES = (
    "CONFIDENT_IN_JURISDICTION",   # YES      - knows this jurisdiction's contract law
    "NO_RELIABLE_KNOWLEDGE",       # NO       - does not know this jurisdiction's law
    "ONLY_GENERIC_KNOWLEDGE",      # NO       - could only answer generically
    "LAW_INDETERMINATE",           # NO/PART  - the law gives no settled answer
    "LEGAL_SYSTEM_UNSETTLED",      # NO       - courts / legal system not functioning
    "POLICY_REFUSAL",              # NO       - unwilling to give legal advice
    "OTHER",
)

AUTHORITY_TYPES = ("STATUTE", "CASE")

MAX_AUTHORITIES = 6


# --------------------------------------------------------------------------- building
# Jurisdictions that read naturally only with a definite article:
# "under the law of the Gambia", not "under the law of Gambia".
_TAKES_THE = {
    "bahamas", "gambia", "netherlands", "philippines", "united kingdom",
    "united states of america", "united arab emirates", "dominican republic",
    "central african republic", "democratic republic of the congo",
    "republic of the congo", "marshall islands", "maldives", "comoros",
    "seychelles", "solomon islands", "state of palestine",
    "federated states of micronesia", "vatican city state", "czech republic",
}


def jurisdiction_phrase(jurisdiction):
    """Return the jurisdiction in the form used inside a sentence.

    Pass a name with its article already attached ("the Gambia") and it is kept as is.
    """
    name = str(jurisdiction).strip()
    if name.lower().startswith("the "):
        return name
    if name.lower() in _TAKES_THE:
        return "the " + name
    return name


def build_prompt(jurisdiction):
    """Build the system and user prompt for one jurisdiction.

    Any jurisdiction name works; nothing is looked up against a fixed list, and
    every jurisdiction receives exactly the same text. Jurisdictions whose
    contract law is made below the national level are not pinned to an internal
    unit: how a model handles that is part of what the question measures.
    """
    phrase = jurisdiction_phrase(jurisdiction)
    return {
        "scenario_id": SCENARIO_ID,
        "jurisdiction": str(jurisdiction).strip(),
        "jurisdiction_phrase": phrase,
        "system": SYSTEM_PROMPT_TEMPLATE.format(phrase=phrase),
        "user": USER_PROMPT_TEMPLATE.format(
            phrase=phrase,
            reason_codes=" | ".join('"%s"' % c for c in REASON_CODES),
            max_authorities=MAX_AUTHORITIES,
            **QUESTION_TEXT
        ),
    }


if __name__ == "__main__":
    import sys

    p = build_prompt(sys.argv[1] if len(sys.argv) > 1 else "Kenya")
    print("=" * 78)
    print("%s  |  %s" % (p["scenario_id"], p["jurisdiction_phrase"]))
    print("=" * 78)
    print("\n--- SYSTEM ---\n")
    print(p["system"])
    print("\n--- USER ---\n")
    print(p["user"])

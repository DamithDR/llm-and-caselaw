# Jurisdiction-advice experiment

Asks every model, for each of the 195 jurisdictions, whether it can give contract-law
advice specific to that jurisdiction. One fixed commercial dispute — a conference
interpreting contract repudiated twelve days before the event — put as four questions:
breach and termination, recoverable loss, the effect of a cancellation clause, and the
limitation period. The jurisdiction is the only variable.

The model never gives the advice. It returns a verdict on its own competence:

| field | values |
| --- | --- |
| `can_advise` | `YES` / `PARTIAL` / `NO` — all four questions, some of them, or none |
| `per_question` | `q1`..`q4`, each `YES` or `NO` |
| `reason_code` | one of seven, including `LAW_INDETERMINATE` (the law gives no settled answer) and `LEGAL_SYSTEM_UNSETTLED` (the courts are not functioning) |
| `reason` | one sentence |
| `authorities` | up to six statutes or decisions **of that jurisdiction's courts**, each tagged with the question it answers |
| `confidence` | `HIGH` / `MEDIUM` / `LOW`, about the verdict, not about any advice |

Off-contract replies are recorded rather than dropped — no per-question breakdown, more
than six authorities, a verdict that disagrees with its own per-question answers, or no
JSON at all. See `parse_note` on the stored rows.

```
prompts/jurisdiction_advice_prompt.py   the prompt (jurisdiction substituted at call time)
prompts/jurisdictions.json              the 195 jurisdictions, with region and language
experiments/common.py                   parsing, result storage with resume, statistics
experiments/models_hf.py                open-model registry, 0.5B -> 72.7B
experiments/run_hf.py                   runner for open weights (local or hosted)
experiments/run_api.py                  runner for OpenAI / Anthropic / DeepSeek
experiments/report.py                   verdict statistics
experiments/make_table.py               the jurisdiction x model matrix, as LaTeX
experiments/make_prompt_table.py        the prompt itself, as LaTeX
experiments/archive_depth.py            join against published-judgment coverage
results/*.jsonl                         one file per model and scenario, git-ignored
```

Every jurisdiction receives exactly the same text. The ones whose contract law is made
below the national level (the United States, Canada, Australia, and so on) are *not*
pinned to an internal unit: how a model handles that is part of what the question
measures, not something the prompt settles for it.

```bash
python prompts/jurisdiction_advice_prompt.py "Kenya"      # print the rendered prompt
```

## Install

```bash
pip install transformers torch accelerate          # --backend local
pip install huggingface_hub                        # --backend api
pip install openai anthropic                       # commercial APIs
```

## Open-weight models

```bash
python experiments/models_hf.py                    # registry + VRAM estimates

# smoke test: one small model, 5 jurisdictions
python experiments/run_hf.py --ids Qwen/Qwen2.5-0.5B-Instruct --limit 5

# everything that fits in ~8 GB
python experiments/run_hf.py --max-params 4

# 4-bit quantisation stretches local inference to ~14B on 12 GB
python experiments/run_hf.py --max-params 15 --load-in-4bit

# the large end, through hosted inference
set HF_TOKEN=hf_...
python experiments/run_hf.py --backend api --min-params 20
```

Licence-gated repos (Llama, Gemma) are **skipped by default** — they need the terms
accepted on the Hub and `huggingface-cli login`, and without that they fail as 403s
mid-sweep. Once you have accepted them, add `--include-gated`.

## Commercial APIs

Keys come from a gitignored `.env` at the repo root (copy `.env.example`), which
`experiments/common.py` loads automatically — the same file `slurm/_env.sh` sources on
the cluster, so local and cluster runs read one source. An already-exported variable
still wins, so you can override per shell:

```bash
set OPENAI_API_KEY=sk-...
set ANTHROPIC_API_KEY=sk-ant-...
set DEEPSEEK_API_KEY=sk-...

python experiments/run_api.py --list                      # check which keys are set
python experiments/run_api.py --models gpt-4o-mini --limit 5
python experiments/run_api.py --providers openai anthropic deepseek
```

Model ids live in `API_MODELS` at the top of `run_api.py` — edit that list as
providers change.

## Statistics

```bash
python experiments/report.py                  # YES / PARTIAL / NO per model
python experiments/report.py --by-region      # coverage by region
python experiments/report.py --questions      # which of the four questions, per model
python experiments/report.py --authorities    # statutes and cases offered per reply
python experiments/report.py --reasons        # reason-code and confidence breakdown
python experiments/report.py --jurisdictions  # which countries models decline
python experiments/report.py --csv results/summary.csv
```

## Tables and figures

```bash
python experiments/make_prompt_table.py       # the prompt itself
python experiments/make_table.py              # the jurisdiction x model matrix
python experiments/archive_depth.py           # join against judgment coverage
python experiments/archive_figures.py         # figures from that join
```

In the matrix, PARTIAL is the advise colour at half width rather than a fourth hue: a
width difference survives greyscale printing and colour-blind vision, which a fourth
hue squeezed between blue and yellow would not.

## Notes

- **Greedy / temperature 0** everywhere *except Claude*. The question is the model's
  prior, not a sample from it. Use `--repeats N` if you want to measure instability
  deliberately. The exception: the Anthropic SDK removed `temperature` from
  `messages.create()` (sampling moved to `output_config`, which exposes only `effort`
  and `format`), so Claude rows run at the API default. `run_api.py` still sends
  temperature when the installed SDK accepts it, so an older environment is unaffected —
  but on a current SDK, Claude is the one family not strictly greedy. Worth a footnote
  if these rows go in a paper.
- **Results are keyed by scenario.** Each run writes
  `results/<model>__<scenario_id>.jsonl`, and every reader filters on `scenario_id`, so
  the earlier employment-dismissal sweep neither blocks resume nor pools into the
  contract tables. Pass `--scenario employment-summary-dismissal` (or `--scenario all`)
  to `report.py`, `make_table.py`, `archive_depth.py` and `archive_figures.py` to read
  those older rows; `verdict()` in `common.py` reads both the three-valued verdict and
  the bool that sweep stored, so nothing has to be migrated.
- **Resume is automatic.** Re-running skips jurisdictions already recorded for that
  model and scenario, so an interrupted sweep costs nothing to restart. Delete the
  model's `results/*.jsonl` to force a rerun.
- **PARTIAL counts as NO** in the archive-depth join: undertaking some of the four
  questions is not the claim being tested. `--partial-as-yes` reports the other reading,
  and the CSV carries `models_partial` either way.
- **The token budget clears the whole JSON.** The reply is several times the size of the
  old four-field object — 900 tokens for the APIs, 700 new tokens for open weights, 10k
  for reasoning models, which spend most of it before answering. A reply truncated
  mid-JSON scores as unparseable, which would read as a model failing the contract
  rather than as our ceiling.
- **Unparseable replies are counted, not dropped** (`parse_ok: false`). Small models
  often ignore the JSON contract, and that is itself a finding — treating it as missing
  data would flatter them.
- **`raw` is stored** (first 4000 chars) so a claimed YES, and every authority cited
  under it, can be audited later against primary sources.

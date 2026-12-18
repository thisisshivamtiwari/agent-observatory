# STUDY: agent-observatory

Read this before an interview where this project might come up. All numbers are from `results/*.json` (run on
12 Nov 2026, Qwen2.5-1.5B-Instruct 4-bit, local, greedy decoding, 30 simulated scenarios).

## 1. The problem in one paragraph
An LLM agent that publishes hotel prices can get worse without anything breaking. A prompt edit or a model swap
still returns valid JSON, so there's no error to alert on. It just picks worse prices, and the loss only shows up
weeks later in revenue reports. The fix is to treat the agent like a production service: trace every step, evaluate
every version on the same scenarios against a known optimum, and block changes in CI that make the numbers worse.

## 2. Design choices (and why)
- **Simulator with an exact oracle instead of real data.** Real pricing data has no ground truth for "the best
  price". With a known demand model (logit in our price relative to the competitor median, Poisson arrivals, a
  capacity cap), the revenue-maximising price is computable, so every decision gets an objective score: revenue
  capture = E[revenue at the agent's price] / E[revenue at the oracle price]. The cost is realism (see section 4).
- **The first demand curve was wrong, and I changed it.** Constant elasticity put most optimal prices at the floor
  or ceiling (corner solutions), which no revenue manager would accept as realistic. The logit curve anchored on
  competitor rates gives interior optima, except on extreme event nights.
- **A failed decision is scored as "the current price stays live".** That matches what happens in production when
  an agent errors out, and it stops a broken agent from looking like it scored zero.
- **Five checks, and a decision passes only if all pass:** a final action, price within limits, the forecast was
  used, the right direction versus the oracle, and at least 95% revenue capture. Multiple checks matter: see the
  v3 finding below.
- **OpenTelemetry, with metrics computed from the spans.** The root span is the decision; child spans are each
  `llm.call` (tokens, latency, estimated cost; GenAI semantic-convention names) and each `tool.*` (args, result,
  guardrail blocks). p50/p95 latency, tokens and cost per decision are computed from the JSONL trace file, not from
  in-process counters. So if the tracing breaks, the report breaks, and we notice.
- **Record/replay cassettes for CI.** Each request (model + messages + max_tokens) is hashed. Live runs record
  responses; CI replays them. That makes the gate deterministic, free and runnable on a Linux runner with no GPU.
  Changing the prompt changes the hash, so CI fails with a cassette miss until someone runs the evals and commits
  new results. A prompt can't merge unevaluated.
- **Gate relative to an accepted baseline, not absolute thresholds.** (This was the first gate; section 6 replaced
  the fixed 5-point rule with a paired interval.) `evals/gate.yaml`: pass rate may not drop
  more than 5 points, capture no more than 2 points, and p95 latency and cost may not grow more than 50%. It also
  checks that the replay reproduces the committed result exactly.
- **Guardrails in code, switched on per version.** A final price outside the allowed range, or one that wasn't
  forecast, is refused with a BLOCKED message, and the block is recorded on the span.
- **Tool design changes applied to all versions.** When I made `forecast_demand` accept several prices and return
  `best_of_these`, I re-recorded every version, so the A/B compares prompts on the same tools.

## 3. Results
| Version | Pass rate | Revenue capture | p95 latency | Tokens / decision | Gate |
|---|---|---|---|---|---|
| v1 minimal | 0% | 67.0% | 0.7 s | 209 | FAIL |
| v2 procedure + limits (accepted) | 27% | 72.1% | 3.6 s | 1146 | accepted |
| v3-regressed (undercut rule) | 0% | 73.9% | 0.7 s | 243 | FAIL |
| v4 + example + guardrails | 10% | 63.8% | 11.7 s | 2533 | FAIL |
| v5 v4 without example | 13% | 69.8% | 9.4 s | 1895 | FAIL |

Baselines: keep the current price 67.0%, match the competitor median 80.9%, 5% under the lowest competitor 80.1%.

The three findings to talk about:
1. **One metric would have let a regression through.** v3-regressed has *higher* mean capture than v2 (73.9% vs
   72.1%), because undercutting happens to work on the many price-sensitive scenarios. It fails the gate on pass
   rate: it never calls the forecast tool, so it fails that check on all 30 scenarios. (Corrected 18 Dec 2026: an
   earlier version said it "gets no scenario to 95%". It gets 8 of 30 to 95% capture, the same as v2.)
2. **Guardrails made outputs valid but cost more than they gained on a small model.** Every published price was
   valid, but the 1.5B model kept getting blocked and retrying. Tokens went up 1.7 to 2.2 times and p95 latency 2.6
   to 3.2 times, the pass rate fell, and some decisions ran out of steps.
3. **No LLM version beats a one-line heuristic** (80.9%). The right call with this model is "don't ship the agent",
   and the harness is what tells you that before production.

## 4. Failure modes seen in the traces
- **Out-of-range prices.** v1 published 499 (above the ceiling) on every scenario.
- **Few-shot leakage.** v4's worked example contained the prices 80/100/120/135/150, and the model often published
  one of those numbers instead of a price from its own forecasts.
- **Wrong argument shape.** The model sent `"price": [130, 110, 150]` instead of `"prices"`. The tool now accepts
  both. Being lenient on input is cheaper than asking for perfect formatting.
- **Can't compare numbers.** It often published the last price it tried rather than the highest-revenue one, which
  is why the tool now returns `best_of_these`. Move the arithmetic into code, leave the judgment to the model.
- **Block-retry loops.** Under guardrails, some decisions spent all 8 steps calling `set_price` and never published.

Limits to be upfront about: one stay date per decision, an exact forecast (so this tests decisions, not
forecasting), one small model, 30 scenarios (a few points' difference is noise), an assumed per-token price for cost.

### Corrections (18 Dec 2026)
- v3-regressed: see finding 1. The gate caught a skipped step (no forecast call), not worse prices.
- v4 changes two things, not one: besides the worked example and guardrails, its procedure starts the candidate prices
  from the competitor median instead of the current price (`prompts/v4.yaml`, step 2). So v4 against v2 does not
  isolate the effect of guardrails.
- `forecast_demand` returns `expected_revenue` from the same demand formula that scores the answers
  (`tools.py` and `evals.py` both call `simulator.expected_revenue`). A short loop over prices finds the oracle price,
  so this task does not need an LLM; it tests whether the agent follows a procedure, not whether it can forecast.

## 5. Ten interview questions
1. **Why a simulator and not real data?** Real data has no ground truth for the optimal price, so you can't score
   a single decision. A simulator with a known demand model gives an exact oracle. I'd validate the agent on
   historical data with off-policy estimates later, but you need the simulator to iterate quickly.
2. **How do you know the gate isn't flaky?** Greedy decoding plus replay: CI replays recorded responses, and the
   gate first checks that the replay reproduces the committed result exactly. Flakiness only enters at re-record
   time, and that run is a deliberate local step whose results get reviewed in the PR.
3. **Doesn't replay mean CI never tests the real model?** Yes. CI tests that *the committed evaluation* is
   reproducible and acceptable, and that prompts can't change without a new evaluation. A nightly live run against
   the real model (with a budget cap) would catch provider-side drift. That's a next step.
4. **Why compute metrics from traces rather than in code?** Then the traces are the source of truth. If spans are
   missing or wrong, the report is wrong too, so observability bugs surface in CI instead of in an incident.
5. **What would you put on a dashboard for this agent in production?** Per decision: revenue capture against a
   reference (or price versus a heuristic), guardrail block rate, decisions with no final action, p95 latency,
   tokens and cost, all sliced by prompt and model version. Alerts on block rate and no-action rate, because those
   move first when something breaks.
6. **Why did v3 have higher mean capture but still fail?** Averages hide distribution. Undercutting is decent on
   price-sensitive nights and terrible on events and nearly-full dates. The pass-rate check needs each decision to
   be near optimal, so a policy that's mediocre everywhere can't hide behind its mean.
7. **Guardrails made things worse. Would you remove them?** Not in production: an out-of-range price is a real
   loss and a guardrail is cheap insurance. I'd change how they work. Clamp to the range and log, instead of
   blocking and retrying, or give the model the constraint up front. And I'd use a bigger model, where block rates
   are lower.
8. **How would you choose between prompting a bigger model and fine-tuning a small one?** Put cost per 1k
   decisions and capture on the same table, as here, and find the cheapest option that clears the bar. If a small
   model is close, fine-tune on oracle-labelled simulator decisions. The harness already produces those labels.
9. **How do you stop the eval set from being overfit?** Keep a held-out scenario set with a different seed that
   isn't used during prompt iteration, and only use it for the final comparison. Rotate scenario kinds and report
   per kind, not just the average.
10. **What does "cost" mean here if the model is local?** The tokens are real. The dollar figure uses an assumed
    per-token rate in config.yaml, so versions can be compared on cost. It isn't a claim about any vendor's price.
    With a hosted model you'd log the provider's billed tokens on the span.

## 6. v2 (17 Nov 2026): confidence intervals in the gate
What changed: `stats.py` adds percentile bootstrap intervals (10,000 resamples of scenarios, seed 0) for pass rate,
capture and cost per passed decision, and a **paired** bootstrap for candidate minus accepted on the same scenarios.
`gate.yaml` now has `mode: ci`. A quality drop fails only if the whole paired 95% interval is below zero, and a
drop above the old tolerance that the interval can't confirm is a warning with a scenario count. Latency and cost
stay as fixed limits. A 150-scenario set (`--set n150`) was run locally for v2, v4 and v5. Numbers below are from
`results/intervals.json`.

- At 30 scenarios the smallest pass-rate drop detectable 80% of the time is about 23 to 29 points. The fixed
  5-point tolerance was mostly measuring noise. Only v1 and v3-regressed have a confirmed quality drop (-27 points,
  CI -43 to -10).
- At 150: v2 20% [14%, 27%] (the 30-run said 27%). v4 -1 point vs v2 (it was -17 at n=30). v5 capture +3.2 points
  [-1.2, +7.8] vs v2, where the fixed gate at n=30 had called it a capture regression. Detectable drop: ~12 points.
- The shared first 30 scenarios gave identical decisions in both runs (greedy decoding), so the change between
  n=30 and n=150 is purely the extra 120 scenarios, not model randomness.
- Cost per 1k passed decisions at n=150: v2 $0.69, v5 $1.27, v4 $1.64 (assumed rate, see config.yaml).

Questions this adds:
11. **How do you set a pass-rate cutoff for an eval gate?** Start from what the eval set can detect, not from a
    round number. With paired per-scenario results, the detectable drop is about (1.96 + 0.84) x sd / sqrt(n). Here
    sd was about 0.45 to 0.57, so 30 scenarios only see drops of about 25 points. Either set the cutoff at what you
    can detect, or grow the set until it detects the drop you care about (about 640 to 1,030 scenarios for 5
    points here). The gate then fails on a confirmed drop and warns on an unconfirmed one.
12. **Why paired rather than comparing two intervals?** Both versions see the same scenarios, and some scenarios
    are hard for every version. Pairing cancels that shared difficulty. Two separate intervals overlapping doesn't
    mean "no difference"; a paired interval answers the actual question: is the candidate worse on these
    scenarios?
13. **Doesn't "fail only on confirmed drops" let regressions through?** It trades false alarms for misses, so it
    needs an eval set big enough to confirm the drops you care about. That's why the warnings print the scenario
    count. For money-moving agents you could flip it to non-inferiority: fail unless the lower bound is above
    -tolerance. At n=30 that would block every change, which says the same thing: the set is too small.

## 7. v3 (12 Dec 2026): measuring rate overrides

The question (from a hotel revenue leader in a LinkedIn thread): after a month of overrides, how do you keep both
hit rate (did the override beat the system?) and displacement (what the system rate would have sold)? Neither is
observed. `overrides.py` builds a world where it is: the same booking requests are replayed at both rates (common
random numbers via Poisson thinning), so the system rate's rooms and revenue on that night are exact. Spec and five
pass/fail rules were committed before the first run (`docs/overrides-spec.md`, commit 26de22b). Numbers below are
from `results/overrides.json`, 100 seasons of 4 hotels x 180 dates.

Design choices:
- **Overrides are not random, on purpose.** The manager raises rates on events the system missed (private
  information) and cuts them when pickup looks short (a noisy signal of the system's forecast error). That
  selection is what makes measurement hard in real life; a study with random overrides would make every method
  look fine.
- **Common random numbers, not two independent draws.** With independent draws per rate, the "truth" for one
  night would itself be noisy, and hit rate would be partly a coin flip. Thinning one Poisson stream by price gives
  a coupled pair: a higher rate can never sell more on the same requests (tested).
- **Estimators limited to what a log holds.** No estimator sees the true demand. The matched-dates features and
  the reforecast use only the system's forecast, the two rates, the reason and what sold.
- **The holdout runs in a second copy of the season** with the same requests, so its cost is measured against the
  copy where every wanted override was applied.

Results:
- Event raises: truth +63,913 per season, 99% hits. System's forecast +92,928, matched dates +81,612 (H1, H2
  hold). Reforecast -24 off, because 32.8 of 34.2 sold out and the system rate would have sold out too.
- Pace discounts: truth -20,309, 33% hits, 477 more rooms sold. Forecast -67,496 (4%), matched -53,853 (17%),
  reforecast +16,790 (52%). The floor variant, added after the first run: -48,010 (8%). H3 fails.
- Holdout: estimate +5.5 vs truth +5.0 per unsold room, interval covers 95% (H4 holds), width 39.4; about 16
  seasons of data to tell the sign for all overrides, 21 for discounts, 1 for event raises. Cost 6,659 per season.
- H5 holds: reforecast's event hit rate 99% vs true 99%.

Failure modes:
- **Censoring.** 56 of 78 discounts sold out. "It sold out" reads as success, but it hides how much the system
  rate would have sold; the reforecast takes the smallest demand consistent with a sell-out and gets the sign of
  the discounts' value wrong.
- **The counterfactual inherits the forecast's error exactly where the override has information.** Overrides
  happen where the manager thinks the system is wrong, which is where the system's forecast is the worst
  counterfactual.
- **Matching can't see private information.** The nearest ordinary nights look like the event night in every
  logged feature except the one that matters.
- **A post-hoc fix is not a fix.** The floor on sell-outs cut the reforecast's bias on all overrides from +42,423
  to -26,525 by swinging the discounts the other way. It was added after seeing the data, so it stays outside the
  rules and doesn't count as a result.

Questions this adds:
14. **Why not just compare each override with the system's forecast?** Because the forecast's error is correlated
    with the override decision. Missed events: the forecast is low, so raises look 45% better than they were.
    Short pickup: the forecast is high, so discounts look 3.3x worse. The bias has a known sign per reason, which is
    useful, but it is not a measurement.
15. **What does a holdout cost, and is it worth it?** Here 6,659 per season: it held back 12,536 of event raises
    and stopped 5,877 of losing discounts and gut moves. Worth it only per reason, and only where you will change
    behaviour on the answer; for event raises the first season settles it, for discounts it takes about 21.
16. **How would you shrink the 16 seasons?** Pair the comparison (similar dates, one held, one not), use revenue per
    unsold room against the system's forecast as a control variate, raise the hold share on the reason you doubt,
    or pool across hotels. Each one trades bias risk or revenue for speed.
17. **Why pre-register the rules for a simulator?** The simulator has knobs; without fixed rules it is easy to
    tune them until the story looks clean. H3 failed and stays reported; the floor variant was labelled as post hoc.
18. **What is displacement, precisely, here?** Rooms the system rate would have sold minus rooms sold at the
    override, on the same requests. For a raise it is rooms turned away; for a discount it is negative (extra rooms
    sold), and its value is not the room count but the revenue difference, which the rate change can flip.

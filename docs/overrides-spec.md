# Override study: spec and pass/fail rules (written 12 Dec 2026, before the first run)

## The question
A revenue manager overrides the pricing system's rate on some stay dates. A month later the team wants two numbers
per override and per reason: **hit rate** (did the override earn more than the system rate would have?) and
**displacement** (the rooms the system rate would have sold that the override turned away, or the reverse). Neither
is observed: only one price was on sale. This study asks which way of estimating them from an ordinary override log
gets close to the truth, using a simulator where the truth is known.

The question came from a hotel revenue leader in a LinkedIn thread. One person's question; the study is a simulator,
not data from any hotel or system.

## World (all synthetic, `overrides.py`)
- A season = 4 simulated hotels x 180 stay dates, one pricing decision per date, using the repo's demand model
  (logit demand around the competitor median, Poisson booking requests, sales capped at rooms left).
- 12% of dates have a local event (2.5x demand, guests less price sensitive, competitors up 25%).
- **System (RMS)**: forecasts demand with lognormal error (sigma 0.15, mean-one). It knows half of the events; on the
  other half it prices as if the night were ordinary. Its rate is the revenue-maximising price under its own forecast.
- **Revenue manager**: knows every event. Three override reasons, logged truthfully:
  - `event`: on 80% of the events the system missed, raises the rate 25%.
  - `pace`: reads the pickup, a noisy signal of how far the system's forecast is off; when it looks 15%+ short on a
    date with 30%+ of rooms unsold, discounts 15% with probability 0.7.
  - `gut`: on 4% of the remaining dates, moves the rate 10% up or down at random.
- **Outcomes with common random numbers**: each date draws its booking requests once (Poisson thinning), so the
  rooms the system rate *would have sold* on that same night are known exactly. Truth per override =
  revenue at the override rate minus revenue at the system rate, on the same requests.

## Estimators (what a team can compute from its log)
1. `rms_forecast`: the system's own forecast at its rate is the counterfactual.
2. `matched_dates`: the 5 nearest dates left alone at the same hotel (days to arrival, share of rooms unsold,
   competitor level, the system's forecast, weekend), revenue per unsold room scaled to this date.
3. `reforecast`: after the night, rescale the system's forecast so it matches what actually sold at the override
   rate, then read off what the system rate would have sold (keeps the system's price sensitivity).
4. `holdout`: the manager logs every override they want; the tool keeps the system rate on a random 20% of them.
   Average effect per reason = applied minus held revenue per unsold room, with a 95% interval (Welch). No per-date
   hit rate. Run in a second copy of each season with the same requests, so its cost is measured too.

## Pass/fail rules (fixed before the first run; reported whether they hold or not)
Over 100 seeded seasons:
- **H1** `rms_forecast` overstates the total value of `event` overrides: mean bias > 0 and positive in at least 90%
  of seasons.
- **H2** `matched_dates` also overstates `event` overrides (the manager's private information is not in the
  matching features): mean bias > 0 and positive in at least 90% of seasons.
- **H3** `reforecast` has a smaller mean absolute error than both `rms_forecast` and `matched_dates` on the total
  value of all overrides.
- **H4** the holdout's 95% interval for the average effect of all overrides covers the season's true average
  effect in 90% to 99% of seasons.
- **H5** `reforecast`'s hit rate for `event` overrides is within 10 points of the true hit rate (mean over seasons).
- Reported, no rule: hit-rate error per estimator and reason; displacement per reason; the revenue the holdout
  costs (true value of the held overrides).

CI reruns the study and fails if the result differs from `results/overrides.json`.

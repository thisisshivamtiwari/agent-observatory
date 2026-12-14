"""Override study: how well can a revenue team measure its own rate overrides? (spec: docs/overrides-spec.md)

A season is 4 simulated hotels x 180 stay dates. The system (RMS) prices each date from its own forecast; a revenue
manager overrides some dates for a logged reason. Booking requests are drawn once per date and thinned by price
(common random numbers), so the rooms and revenue the system rate would have earned on that same night are known
exactly. Four estimators a team could run on its override log are scored against that truth.

Everything here is a simulator: no hotel, system or guest data.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass

import numpy as np

from .agent import ROOT

RESULTS = ROOT / "results" / "overrides.json"
SAMPLE_LOG = ROOT / "data" / "override_log_sample.csv"

HOTELS, DATES, SEASONS = 4, 180, 100
EVENT_P, EVENT_DEMAND, EVENT_SENS, EVENT_COMP = 0.12, 2.5, 0.6, 0.25
RMS_SIGMA, RMS_KNOWS_EVENT = 0.15, 0.5
EVENT_OVERRIDE_P, EVENT_RAISE = 0.8, 1.25
PACE_GAP, PACE_UNSOLD, PACE_P, PACE_CUT, PACE_NOISE = 0.85, 0.3, 0.7, 0.85, 0.15
GUT_P, GUT_MOVE = 0.04, 0.10
HOLDOUT, K_MATCH = 0.2, 5
GRID = np.round(np.arange(0.6, 2.2001, 0.02), 2)  # price grid as multiples of the hotel's usual rate
REASONS = ("event", "pace", "gut")
ESTIMATORS = ("rms_forecast", "matched_dates", "reforecast", "reforecast_floor")
POST_HOC = ("reforecast_floor",)  # added after the first run showed sell-out censoring; outside the pass/fail rules
_LOGFACT = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 1001)))])


def demand(base, sens, price, anchor):
    """Expected booking requests at `price` (the repo's logit demand curve, vectorised)."""
    return 2.0 * base / (1.0 + np.exp(sens * (price / anchor - 1.0)))


def expected_sold(lam, k):
    """E[min(D, k)] for D ~ Poisson(lam), broadcast over arrays: sum over j < k of P(D > j)."""
    lam, k = np.broadcast_arrays(np.maximum(np.asarray(lam, float), 1e-12), np.asarray(k))
    j = np.arange(int(k.max()))
    logpmf = -lam[..., None] + j * np.log(lam)[..., None] - _LOGFACT[j]
    tail = 1.0 - np.cumsum(np.exp(logpmf), axis=-1)
    return np.where(j < k[..., None], np.clip(tail, 0.0, None), 0.0).sum(axis=-1)


@dataclass
class Season:
    """One season of dates (flat arrays, one entry per hotel-date) and what happened on each."""

    hotel: np.ndarray
    weekend: np.ndarray
    days: np.ndarray
    capacity: np.ndarray
    rooms_left: np.ndarray
    ref: np.ndarray
    anchor: np.ndarray
    base: np.ndarray
    sens: np.ndarray
    event: np.ndarray
    rms_base: np.ndarray
    rms_sens: np.ndarray
    sys_price: np.ndarray
    reason: np.ndarray  # "" = left alone
    want_price: np.ndarray
    held: np.ndarray  # holdout copy only: the tool kept the system rate
    sold_sys: np.ndarray  # rooms the system rate sells on this night's requests
    sold_want: np.ndarray  # rooms the wanted override rate sells on the same requests


def simulate(seed: int) -> Season:
    rng = np.random.default_rng([seed, 1])
    hotel = np.repeat(np.arange(HOTELS), DATES)
    n = hotel.size
    cap = rng.choice([60, 90, 120, 180], size=HOTELS)[hotel]
    ref = rng.choice([90.0, 110.0, 130.0, 160.0], size=HOTELS)[hotel]
    weekend = np.tile(np.isin(np.arange(DATES) % 7, (4, 5)), HOTELS)
    days = rng.integers(1, 31, n)
    rooms_left = np.maximum(1, cap - np.round(cap * rng.uniform(0.3, 0.8, n)).astype(int))
    base = cap * rng.uniform(0.2, 0.6, n) * np.where(weekend, 1.2, 1.0)
    sens = rng.uniform(3.0, 7.0, n)
    comp = rng.uniform(-0.05, 0.08, n) + rng.normal(0, 0.02, n)
    event = rng.random(n) < EVENT_P
    base = np.where(event, base * EVENT_DEMAND, base)
    sens = np.where(event, sens * EVENT_SENS, sens)
    anchor = ref * (1 + comp + np.where(event, EVENT_COMP, 0.0))

    # The system sees competitor rates and half the events; its demand forecast has mean-one lognormal error.
    rms_knows = event & (rng.random(n) < RMS_KNOWS_EVENT)
    missed = event & ~rms_knows
    noise = np.exp(rng.normal(-(RMS_SIGMA**2) / 2, RMS_SIGMA, n))
    rms_base = np.where(missed, base / EVENT_DEMAND, base) * noise
    rms_sens = np.where(missed, sens / EVENT_SENS, sens)
    grid = ref[:, None] * GRID[None, :]
    rev = grid * expected_sold(demand(rms_base[:, None], rms_sens[:, None], grid, anchor[:, None]), rooms_left[:, None])
    sys_price = np.round(grid[np.arange(n), rev.argmax(axis=1)])

    # The revenue manager knows every event and reads pickup (a noisy view of how far off the forecast is).
    reason = np.full(n, "", dtype=object)
    mult = np.ones(n)
    ev = missed & (rng.random(n) < EVENT_OVERRIDE_P)
    reason[ev], mult[ev] = "event", EVENT_RAISE
    signal = np.log(base / rms_base) + rng.normal(0, PACE_NOISE, n)
    pace = (reason == "") & (signal < math.log(PACE_GAP)) & (rooms_left / cap >= PACE_UNSOLD) & (rng.random(n) < PACE_P)
    reason[pace], mult[pace] = "pace", PACE_CUT
    gut = (reason == "") & (rng.random(n) < GUT_P)
    reason[gut], mult[gut] = "gut", 1 + GUT_MOVE * rng.choice([-1.0, 1.0], n)[gut]
    want_price = np.clip(np.round(sys_price * mult), np.round(ref * GRID[0]), np.round(ref * GRID[-1]))

    # Common random numbers: requests at price 0 are Poisson(2 * base); each one books at price p if its uniform
    # draw is below demand(p) / (2 * base). So both rates face the very same guests.
    draws = np.random.default_rng([seed, 2])
    sold_sys, sold_want = np.zeros(n, int), np.zeros(n, int)
    t_sys = demand(base, sens, sys_price, anchor) / (2 * base)
    t_want = demand(base, sens, want_price, anchor) / (2 * base)
    for i in range(n):
        u = draws.random(draws.poisson(2 * base[i]))
        sold_sys[i] = min(int((u < t_sys[i]).sum()), rooms_left[i])
        sold_want[i] = min(int((u < t_want[i]).sum()), rooms_left[i])
    held = (reason != "") & (np.random.default_rng([seed, 3]).random(n) < HOLDOUT)
    return Season(hotel, weekend, days, cap, rooms_left, ref, anchor, base, sens, event, rms_base, rms_sens, sys_price,
                  reason, want_price, held, sold_sys, sold_want)  # fmt: skip


def counterfactuals(s: Season) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each estimator's guess of (rooms, revenue) at the system rate on overridden dates, from the log alone.
    The log holds what a team has: both rates, the reason, the system's forecast, what sold."""
    o = s.reason != ""
    sold = s.sold_want
    rms_lam = demand(s.rms_base, s.rms_sens, s.sys_price, s.anchor)
    rms_rooms = expected_sold(rms_lam, s.rooms_left)
    out = {"rms_forecast": (rms_rooms, s.sys_price * rms_rooms)}

    # Matched dates: nearest dates left alone at the same hotel, per unsold room.
    feats = np.column_stack([s.days, s.rooms_left / s.capacity, s.anchor / s.ref, s.rms_base / s.capacity, s.weekend])
    m_rooms, m_rev = np.full(o.size, np.nan), np.full(o.size, np.nan)
    for h in range(HOTELS):
        at = s.hotel == h
        f = feats[at]
        z = (f - f.mean(0)) / np.where(f.std(0) > 0, f.std(0), 1.0)
        pool = np.flatnonzero(s.reason[at] == "")
        per_room = s.sold_sys[at][pool] / s.rooms_left[at][pool]
        per_room_rev = per_room * s.sys_price[at][pool]
        for i in np.flatnonzero(s.reason[at] != ""):
            nn = np.argsort(((z[pool] - z[i]) ** 2).sum(1))[:K_MATCH]
            g = np.flatnonzero(at)[i]
            m_rooms[g] = per_room[nn].mean() * s.rooms_left[g]
            m_rev[g] = per_room_rev[nn].mean() * s.rooms_left[g]
    out["matched_dates"] = (m_rooms, m_rev)

    # Reforecast: scale the system's demand so it explains what sold at the override rate, keep its price
    # sensitivity, read off the system rate. A sell-out only bounds the scale from below; the bisection then
    # settles on the smallest scale that sells out.
    lo, hi = np.full(o.size, 0.02), np.full(o.size, 50.0)
    lam_want = demand(s.rms_base, s.rms_sens, s.want_price, s.anchor)
    target = np.where(sold >= s.rooms_left, s.rooms_left - 0.5, sold)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        under = expected_sold(mid * lam_want, s.rooms_left) < target
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    scale = np.sqrt(lo * hi)
    r_rooms = expected_sold(scale * rms_lam, s.rooms_left)
    out["reforecast"] = (r_rooms, s.sys_price * r_rooms)
    # Post hoc: a sell-out says demand was at least this high, not that it was this low, so never scale the
    # system's forecast down on a sold-out night.
    floored = np.where(sold >= s.rooms_left, np.maximum(scale, 1.0), scale)
    f_rooms = expected_sold(floored * rms_lam, s.rooms_left)
    out["reforecast_floor"] = (f_rooms, s.sys_price * f_rooms)
    return out


def season_metrics(s: Season) -> dict:
    """Truth and every estimator, per reason and for all overrides (no holdout: every wanted override applied)."""
    o = s.reason != ""
    rev_want = s.want_price * s.sold_want
    true_value = rev_want - s.sys_price * s.sold_sys
    true_disp = s.sold_sys - s.sold_want
    cf = counterfactuals(s)
    out = {}
    for r in (*REASONS, "all"):
        sel = o if r == "all" else s.reason == r
        row = {
            "n": int(sel.sum()),
            "sold_out": int((sel & (s.sold_want >= s.rooms_left)).sum()),
            "true": {
                "value": float(true_value[sel].sum()),
                "hit_rate": float((true_value[sel] > 0).mean()) if sel.any() else None,
                "displacement": float(true_disp[sel].sum()),
            },
        }
        for e, (rooms, rev) in cf.items():
            est = rev_want[sel] - rev[sel]
            row[e] = {
                "value": float(est.sum()),
                "hit_rate": float((est > 0).mean()) if sel.any() else None,
                "displacement": float((rooms[sel] - s.sold_want[sel]).sum()),
            }
        out[r] = row
    return out


def holdout_metrics(s: Season) -> dict:
    """The same season with 20% of wanted overrides held at the system rate: the effect per unsold room, applied
    minus held, against the true average effect over every wanted override; and what the holdout cost.
    Added 14 Dec 2026: displacement from the same holdout, as rooms sold per unsold room, held minus applied (the
    sign of the displacement table: negative = the override sold more)."""
    rev_sys_room = s.sys_price * s.sold_sys / s.rooms_left
    rev_want_room = s.want_price * s.sold_want / s.rooms_left
    true_room = rev_want_room - rev_sys_room
    occ_sys, occ_want = s.sold_sys / s.rooms_left, s.sold_want / s.rooms_left
    true_value = s.want_price * s.sold_want - s.sys_price * s.sold_sys
    out = {}
    for r in (*REASONS, "all"):
        sel = (s.reason != "") if r == "all" else (s.reason == r)
        a, b = rev_want_room[sel & ~s.held], rev_sys_room[sel & s.held]
        row = {"n_applied": int(a.size), "n_held": int(b.size), "true_effect": float(true_room[sel].mean())}
        row["cost"] = float(true_value[sel & s.held].sum())
        if a.size >= 2 and b.size >= 2:
            d, se = a.mean() - b.mean(), math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
            row |= {"estimate": float(d), "ci95": [float(d - 1.96 * se), float(d + 1.96 * se)]}
            row["covers"] = bool(row["ci95"][0] <= row["true_effect"] <= row["ci95"][1])
            x, y = occ_sys[sel & s.held], occ_want[sel & ~s.held]
            dd, dse = x.mean() - y.mean(), math.sqrt(x.var(ddof=1) / x.size + y.var(ddof=1) / y.size)
            row["disp"] = {"true": float((occ_sys - occ_want)[sel].mean()), "estimate": float(dd),
                           "ci95": [float(dd - 1.96 * dse), float(dd + 1.96 * dse)]}  # fmt: skip
            row["disp"]["covers"] = bool(row["disp"]["ci95"][0] <= row["disp"]["true"] <= row["disp"]["ci95"][1])
        out[r] = row
    return out


def write_sample_log(s: Season) -> None:
    """The override log the holdout copy of one season produces (hotel 0): the columns every estimator needs,
    including the rate the manager wanted on the dates the tool held at the system rate."""
    SAMPLE_LOG.parent.mkdir(exist_ok=True)
    rms_rooms = expected_sold(demand(s.rms_base, s.rms_sens, s.sys_price, s.anchor), s.rooms_left)
    applied = np.where(s.held, s.sys_price, s.want_price)
    sold = np.where(s.held, s.sold_sys, s.sold_want)
    with SAMPLE_LOG.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hotel", "stay_date", "days_to_arrival", "rooms_left", "system_rate", "wanted_rate", "reason", "held",
                    "applied_rate", "system_forecast_rooms_at_system_rate", "rooms_sold", "revenue"])  # fmt: skip
        for i in np.flatnonzero((s.hotel == 0) & (s.reason != "")):
            w.writerow([f"H{s.hotel[i] + 1}", f"D{i % DATES + 1:03d}", s.days[i], s.rooms_left[i], int(s.sys_price[i]),
                        int(s.want_price[i]), s.reason[i], bool(s.held[i]), int(applied[i]), round(float(rms_rooms[i]), 1),
                        sold[i], int(applied[i] * sold[i])])  # fmt: skip


def summarise(seasons: list[dict], holdouts: list[dict]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 4) if xs else None

    table = {}
    for r in (*REASONS, "all"):
        rows = [m[r] for m in seasons]
        t = {
            "n_per_season": mean([x["n"] for x in rows]),
            "sold_out_per_season": mean([x["sold_out"] for x in rows]),
            "true_value": mean([x["true"]["value"] for x in rows]),
            "true_hit_rate": mean([x["true"]["hit_rate"] for x in rows]),
            "true_displacement": mean([x["true"]["displacement"] for x in rows]),
        }
        for e in ESTIMATORS:
            bias = [x[e]["value"] - x["true"]["value"] for x in rows]
            t[e] = {
                "value": mean([x[e]["value"] for x in rows]),
                "value_bias": mean(bias),
                "value_mae": mean([abs(b) for b in bias]),
                "share_seasons_overstated": mean([b > 0 for b in bias]),
                "hit_rate": mean([x[e]["hit_rate"] for x in rows]),
                "displacement": mean([x[e]["displacement"] for x in rows]),
            }
        h = [x[r] for x in holdouts]
        width = mean([x["ci95"][1] - x["ci95"][0] if "ci95" in x else None for x in h])
        effect = mean([x["true_effect"] for x in h])
        t["holdout"] = {
            "estimate": mean([x.get("estimate") for x in h]),
            "true_effect": effect,
            "coverage": mean([x.get("covers") for x in h]),
            "ci_width": width,
            # seasons to pool before the interval's half-width is smaller than the true effect (width ~ 1/sqrt(n))
            "seasons_to_resolve": math.ceil((width / 2 / abs(effect)) ** 2) if width and effect else None,
            "seasons_with_interval": sum("ci95" in x for x in h),
            "cost": mean([x["cost"] for x in h]),
            "n_held": mean([x["n_held"] for x in h]),
        }
        dh = [x["disp"] for x in h if "disp" in x]
        d_width, d_true = mean([x["ci95"][1] - x["ci95"][0] for x in dh]), mean([x["true"] for x in dh])
        t["holdout_displacement"] = {
            "unit": "rooms sold per unsold room, held minus applied",
            "estimate": mean([x["estimate"] for x in dh]),
            "true": d_true,
            "coverage": mean([x["covers"] for x in dh]),
            "ci_width": d_width,
            "seasons_to_resolve": math.ceil((d_width / 2 / abs(d_true)) ** 2) if d_width and d_true else None,
            "seasons_with_interval": len(dh),
        }
        table[r] = t
    ev, al = table["event"], table["all"]
    hyp = {
        "H1_rms_forecast_overstates_event": ev["rms_forecast"]["value_bias"] > 0
        and ev["rms_forecast"]["share_seasons_overstated"] >= 0.9,
        "H2_matched_dates_overstates_event": ev["matched_dates"]["value_bias"] > 0
        and ev["matched_dates"]["share_seasons_overstated"] >= 0.9,
        "H3_reforecast_smallest_mae_all": al["reforecast"]["value_mae"]
        < min(al["rms_forecast"]["value_mae"], al["matched_dates"]["value_mae"]),
        "H4_holdout_coverage_90_99": al["holdout"]["coverage"] is not None and 0.9 <= al["holdout"]["coverage"] <= 0.99,
        "H5_reforecast_event_hit_rate_within_10pts": abs(ev["reforecast"]["hit_rate"] - ev["true_hit_rate"]) <= 0.10,
    }
    return {"table": table, "hypotheses": hyp}


def run(n_seasons: int = SEASONS) -> dict:
    seasons, holdouts = [], []
    for seed in range(n_seasons):
        s = simulate(seed)
        if seed == 0:
            write_sample_log(s)
        seasons.append(season_metrics(s))
        holdouts.append(holdout_metrics(s))
    config = {
        "seasons": n_seasons, "hotels": HOTELS, "dates_per_hotel": DATES, "event_share": EVENT_P,
        "rms_forecast_sigma": RMS_SIGMA, "rms_knows_event_share": RMS_KNOWS_EVENT, "event_raise": EVENT_RAISE,
        "pace_cut": PACE_CUT, "gut_move": GUT_MOVE, "holdout_share": HOLDOUT, "k_match": K_MATCH,
        "post_hoc_estimators": list(POST_HOC),
    }  # fmt: skip
    return {"config": config, **summarise(seasons, holdouts)}


def same(a, b) -> bool:
    """Equal up to float noise across platforms (relative 1e-6); counts, flags and hypotheses must match exactly."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b


def main(check: bool = False) -> int:
    result = run()
    text = json.dumps(result, indent=1) + "\n"
    if check:
        same_result = same(json.loads(text), json.loads(RESULTS.read_text()))
        print("overrides: reproduces results/overrides.json" if same_result else "overrides: DIFFERS from results/overrides.json")
        return 0 if same_result else 1
    RESULTS.write_text(text)
    for k, v in result["hypotheses"].items():
        print(k, "PASS" if v else "FAIL")
    return 0

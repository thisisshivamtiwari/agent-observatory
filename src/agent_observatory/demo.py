"""A short terminal walk-through used for the demo video: replay the accepted version, open one decision's trace,
then show the gate rejecting a broken prompt edit. Reads only committed files."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from .agent import ROOT
from .evals import run_eval
from .gate import gate
from .llm import ReplayClient
from .tracing import read_spans

B, DIM, GRN, RED, CYN, END = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[36m", "\033[0m"


def pause(s: float = 0.6) -> None:
    time.sleep(s)


def span_tree(version: str, scenario: str) -> list[str]:
    spans = read_spans(ROOT / "traces" / f"{version}-mlx.jsonl")
    root = next(s for s in spans if s["name"] == "decision" and s["attributes"]["scenario.id"] == scenario)
    kids = sorted((s for s in spans if s["trace_id"] == root["trace_id"] and s is not root), key=lambda s: s["start_ns"])
    llm_ms = sum(s["attributes"].get("llm.latency_ms", 0) for s in kids)
    lines = [f"{B}decision{END} {scenario}  prompt {version}  {llm_ms:,.0f} ms model time"]
    for i, s in enumerate(kids):
        a, last = s["attributes"], i == len(kids) - 1
        branch = "└─" if last else "├─"
        if s["name"] == "llm.call":
            tokens = f"{a['gen_ai.usage.input_tokens']} in / {a['gen_ai.usage.output_tokens']} out tokens"
            detail = f"{tokens}  {a['llm.latency_ms']:,.0f} ms"
            lines.append(f"  {branch} {CYN}llm.call{END}   {DIM}{detail}{END}")
        else:
            args = a.get("tool.args", "")
            lines.append(f"  {branch} {GRN}{s['name']}{END} {DIM}{args[:52]}{END}")
    return lines


def main() -> int:
    print(f"{B}1. Replay the accepted prompt (v2) on 30 simulated stay dates{END}")
    print(f"{DIM}   recorded model responses, so CI needs no GPU and no API key{END}")
    with tempfile.TemporaryDirectory() as tmp:
        accepted = run_eval("v2", ReplayClient(ROOT / "cassettes" / "v2.jsonl"), "replay", Path(tmp), Path(tmp))
    pause()
    o = accepted["ops"]
    print(f"   pass rate {accepted['pass_rate']:.0%} · revenue capture {accepted['revenue_capture_mean']:.1%} of the optimum")
    print(f"   p95 {o['latency_ms_p95'] / 1000:.1f} s per decision · {o['tokens_per_decision']:.0f} tokens per decision")
    pause(1.2)
    row = next(r for r in accepted["rows"] if r["passed"])
    print(f"\n{B}2. Open one decision's trace{END}")
    pause()
    for line in span_tree("v2", row["scenario"]):
        print(line)
        pause(0.25)
    print(f"   published {row['agent_price']:g} · best possible {row['oracle_price']:g} · {row['capture']:.0%} of the optimum")
    pause(1.2)
    print(f'\n{B}3. Someone edits the prompt: "undercut the lowest competitor by 5%"{END}')
    pause()
    bad = json.loads((ROOT / "results" / "eval-v3-regressed.json").read_text())
    for f in gate(ROOT / "results" / "eval-v3-regressed.json")[0]:
        print(f"   {RED}GATE FAIL{END} {f}")
    print(f"   {RED}{B}gate: FAIL{END}, so CI goes red on the pull request")
    pause(0.8)
    bad_c, ok_c = bad["revenue_capture_mean"], accepted["revenue_capture_mean"]
    print(f"   {DIM}mean revenue capture alone would have passed it: {bad_c:.1%} vs {ok_c:.1%}{END}")
    return 0


RULES = {
    "H1": "the system's forecast overstates event raises",
    "H2": "matched dates overstate event raises",
    "H3": "the reforecast has the smallest error overall",
    "H4": "the holdout interval covers the truth 90-99%",
    "H5": "the reforecast's event hit rate is within 10 points",
}


def overrides_main(step: float = 0.6) -> int:
    """Walk-through of the override study for its demo video. Reads results/overrides.json and the sample log."""
    import csv

    r = json.loads((ROOT / "results" / "overrides.json").read_text())
    t, c = r["table"], r["config"]

    def money(x: float) -> str:
        return f"{x:+,.0f}"

    print(f"{B}1. The override log{END} {DIM}(simulated hotel 1, one season){END}")
    rows = list(csv.DictReader((ROOT / "data" / "override_log_sample.csv").open()))
    picks = [next(x for x in rows if x["reason"] == k) for k in ("event", "pace")] + [
        next(x for x in rows if x["held"] == "True")
    ]
    for x in picks:
        held = f"  {CYN}held{END}" if x["held"] == "True" else ""
        print(f"   {x['stay_date']}  {x['reason']:<5} system {x['system_rate']} -> wanted {x['wanted_rate']}"
              f"  sold {x['rooms_sold']}/{x['rooms_left']}{held}")  # fmt: skip
        pause(step)
    print(f"   {DIM}{c['seasons']} seasons x {c['hotels']} hotels x {c['dates_per_hotel']} nights{END}")
    print(f"   {DIM}same guests replayed at both rates: the truth is known{END}")
    pause(2 * step)

    e = t["event"]
    print(f"\n{B}2. Raising the rate on events the system missed{END}")
    pause(step)
    print(f"   truth                {money(e['true_value'])} per season, {e['true_hit_rate']:.0%} beat the system")
    print(f"   system's forecast    {RED}{money(e['rms_forecast']['value'])}{END}  overstated")
    print(f"   matched dates        {RED}{money(e['matched_dates']['value'])}{END}  overstated")
    print(f"   reforecast           {GRN}{money(e['reforecast']['value'])}{END}")
    pause(2 * step)

    p = t["pace"]
    print(f"\n{B}3. Discounting when pickup looks slow{END}")
    pause(step)
    print(f"   truth                {money(p['true_value'])} per season, {p['true_hit_rate']:.0%} beat the system")
    print(f"   {DIM}{p['sold_out_per_season']:.0f} of {p['n_per_season']:.0f} discounted nights sold out{END}")
    for k, name in (("rms_forecast", "system's forecast"), ("matched_dates", "matched dates"), ("reforecast", "reforecast")):
        flag = "  wrong sign" if (p[k]["value"] > 0) != (p["true_value"] > 0) else ""
        print(f"   {name:<20} {RED}{money(p[k]['value'])}{END}  hit rate {p[k]['hit_rate']:.0%}{RED}{flag}{END}")
        pause(step)
    pause(step)

    h = t["all"]["holdout"]
    print(f"\n{B}4. Holdout: system rate kept on a random {c['holdout_share']:.0%}{END}")
    pause(step)
    print(f"   estimate {h['estimate']:+.1f} vs truth {h['true_effect']:+.1f} per unsold room")
    print(f"   interval covers the truth in {h['coverage']:.0%} of seasons")
    print(f"   {DIM}but +/- {h['ci_width'] / 2:.1f}: about {h['seasons_to_resolve']} seasons to tell the sign{END}")
    print(f"   {DIM}cost {h['cost']:,.0f} per season{END}")
    pause(2 * step)

    print(f"\n{B}5. Rules fixed before the first run{END}")
    for k, ok in r["hypotheses"].items():
        print(f"   {GRN + 'holds' if ok else RED + 'fails'}{END}  {k[:2]} {RULES[k[:2]]}")
        pause(step / 2)
    return 0

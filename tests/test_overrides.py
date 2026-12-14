import numpy as np

from agent_observatory import overrides as o
from agent_observatory.simulator import Scenario, expected_rooms_sold


def test_vectorised_expected_sold_matches_the_simulator():
    s = Scenario("x", 5, 100, 40, 100.0, 100.0, 30.0, 4.0, (100.0,) * 4, 60.0, 220.0)
    for price in (60.0, 100.0, 150.0, 220.0):
        lam = o.demand(s.base_demand, s.sensitivity, price, 100.0)
        assert abs(float(o.expected_sold(lam, s.rooms_left)) - expected_rooms_sold(s, price)) < 1e-9


def test_seasons_are_seeded():
    a, b = o.simulate(3), o.simulate(3)
    assert np.array_equal(a.sold_want, b.sold_want) and np.array_equal(a.reason, b.reason)


def test_common_random_numbers():
    s = o.simulate(0)
    alone = s.reason == ""
    assert np.array_equal(s.sold_sys[alone], s.sold_want[alone])  # same rate, same guests, same sales
    up, down = s.want_price > s.sys_price, s.want_price < s.sys_price
    assert (s.sold_want[up] <= s.sold_sys[up]).all() and (s.sold_want[down] >= s.sold_sys[down]).all()
    assert (s.sold_want <= s.rooms_left).all()


def test_override_reasons_and_holdout():
    s = o.simulate(0)
    assert set(s.reason) <= {"", *o.REASONS}
    assert (s.want_price[s.reason == "event"] > s.sys_price[s.reason == "event"]).all()
    assert (s.want_price[s.reason == "pace"] < s.sys_price[s.reason == "pace"]).all()
    assert not s.held[s.reason == ""].any()
    assert 0.1 < s.held[s.reason != ""].mean() < 0.3


def test_floor_never_lowers_the_reforecast_on_a_sell_out():
    s = o.simulate(1)
    cf = o.counterfactuals(s)
    sold_out = (s.reason != "") & (s.sold_want >= s.rooms_left)
    assert sold_out.any()
    assert (cf["reforecast_floor"][0][sold_out] >= cf["reforecast"][0][sold_out] - 1e-9).all()
    open_dates = (s.reason != "") & ~sold_out
    assert np.allclose(cf["reforecast_floor"][0][open_dates], cf["reforecast"][0][open_dates])


def test_metrics_add_up():
    m = o.season_metrics(o.simulate(2))
    assert m["all"]["n"] == sum(m[r]["n"] for r in o.REASONS)
    assert abs(m["all"]["true"]["value"] - sum(m[r]["true"]["value"] for r in o.REASONS)) < 1e-6


def test_run_is_deterministic():
    assert o.run(2) == o.run(2)


def test_holdout_displacement_matches_its_definition():
    s = o.simulate(3)
    d = o.holdout_metrics(s)["pace"]["disp"]
    sel = s.reason == "pace"
    held, applied = (s.sold_sys / s.rooms_left)[sel & s.held], (s.sold_want / s.rooms_left)[sel & ~s.held]
    assert abs(d["estimate"] - (held.mean() - applied.mean())) < 1e-12
    assert d["ci95"][0] < d["estimate"] < d["ci95"][1] and d["estimate"] < 0  # discounts sell more rooms

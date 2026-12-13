import numpy as np
import pytest

from outbreak.network import Level
from outbreak.policies import RULES, FixedRotation, make_rule, rank_and_sync
from outbreak.sync import INTERNET, SKIP, SMS, Observation


def observe(age, last7=None, prev7=None, level=None, daily_capacity=2, has_sms=True):
    zones = len(age)
    level = np.full(zones, Level.INTERNET) if level is None else np.asarray(level)
    return Observation(
        day=10,
        age=np.asarray(age),
        age_full=np.asarray(age),
        seen_last7=np.zeros(zones) if last7 is None else np.asarray(last7, float),
        seen_prev7=np.zeros(zones) if prev7 is None else np.asarray(prev7, float),
        seen_total=np.zeros(zones),
        level=level,
        feasible=np.column_stack(
            [np.ones(zones, bool), level == 2, has_sms & (level >= 1)]
        ),
        server_up=True,
        tree=False,
        has_sms=has_sms,
        daily_capacity=daily_capacity,
    )


def test_slots_go_to_the_top_reachable_zones():
    seen = observe([1, 9, 5, 7], level=[2, 0, 1, 2])
    assert rank_and_sync(np.array([1, 9, 5, 7]), seen).tolist() == [
        SKIP,
        SKIP,
        SMS,
        INTERNET,
    ]


@pytest.mark.parametrize(
    ("rule", "zone"), [("max_age", 0), ("most_cases", 1), ("age_x_change", 2)]
)
def test_the_rules_pick_what_they_say(rule, zone):
    seen = observe([6, 2, 4], last7=[10, 50, 20], prev7=[8, 45, 10], daily_capacity=1)
    assert np.flatnonzero(make_rule(rule).act(seen)).tolist() == [zone]


def test_max_weight_balances_age_and_change():
    weights = np.log1p([0, 30]) + 0.05
    seen = observe([20, 3], last7=[4, 40], prev7=[4, 10], daily_capacity=1)
    scores = weights * np.array([20 * 22, 3 * 5])
    chosen = np.flatnonzero(make_rule("max_weight").act(seen))[0]
    assert chosen == np.argmax(scores) == 1
    seen = observe([40, 3], last7=[4, 40], prev7=[4, 10], daily_capacity=1)
    assert np.flatnonzero(make_rule("max_weight").act(seen))[0] == 0


def test_max_age_sms_texts_whenever_it_can():
    level = [2, 1, 2, 0]
    with_sms = observe([1, 2, 3, 9], level=level, daily_capacity=3)
    assert make_rule("max_age_sms").act(with_sms).tolist() == [SMS, SMS, SMS, SKIP]
    without = observe([1, 2, 3, 9], level=level, daily_capacity=3, has_sms=False)
    by_internet = [INTERNET, SKIP, INTERNET, SKIP]
    assert make_rule("max_age_sms").act(without).tolist() == by_internet


def test_fixed_rotation_serves_every_zone_in_turn():
    rule = FixedRotation()
    served = [
        int(np.flatnonzero(rule.act(observe([0] * 4, daily_capacity=1)))[0])
        for _ in range(5)
    ]
    assert served == [0, 1, 2, 3, 0]


@pytest.mark.parametrize("name", sorted(RULES))
def test_every_rule_fills_but_never_exceeds_the_daily_capacity(name):
    actions = make_rule(name).act(observe(range(6), last7=range(6), daily_capacity=3))
    assert (actions != SKIP).sum() == 3

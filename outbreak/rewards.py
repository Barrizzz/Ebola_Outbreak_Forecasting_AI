# What this file is for -------------------------------------------------------
# The two rewards the DQN sync policy is trained with (RQ3). Both are given per
# zone per day, so the DQN can learn each zone's share of the value.
#
#   Reward A, fresh data: a penalty when a zone whose cases are changing fast
#       has old data. Following [11] (sources whose status changes more often
#       should be updated more often), the penalty is the data age weighted by
#       how fast the zone's TRUE weekly count is changing.
#
#   Reward B, fresh data + a good forecast: Reward A plus, once a week, a
#       penalty for the forecast error in each zone. [8] showed fresher is not
#       always better, so this rewards syncing what actually improves the
#       forecast.
#
# The rewards may use the truth: they are only a training signal inside the
# simulator. The policy itself only ever sees what the office sees.

from __future__ import annotations

import numpy as np

AGE_CAP_DAYS = 60  # older than this counts as this old
BASE_WEIGHT = 0.05  # every zone carries a small weight, so no zone is ignored forever


def change_weight(true_change: np.ndarray) -> np.ndarray:
    # How much a zone's freshness matters: log(1 + |change in its weekly cases|)
    return np.log1p(np.abs(np.asarray(true_change, float))) + BASE_WEIGHT


def reward_a(age: np.ndarray, true_change: np.ndarray) -> np.ndarray:
    # Per zone: -(change weight) x (data age in weeks)
    return -change_weight(true_change) * np.minimum(np.asarray(age, float), AGE_CAP_DAYS) / 7.0


def forecast_log_error(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    # |log(1 + predicted) - log(1 + true)|: the relative miss, so a big zone and
    # a small zone are judged on the same scale
    return np.abs(np.log1p(np.maximum(np.asarray(predicted, float), 0.0)) - np.log1p(np.asarray(truth, float)))


def reward_b(
    age: np.ndarray,
    true_change: np.ndarray,
    forecast_error: np.ndarray,
    weekly: bool,
    error_weight: float = 1.0,
) -> np.ndarray:
    # Reward A, plus on the weekly forecast day a penalty of the forecast error
    reward = reward_a(age, true_change)
    if weekly:
        reward = reward - error_weight * np.asarray(forecast_error, float)
    return reward

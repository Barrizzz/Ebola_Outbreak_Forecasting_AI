"""Reward functions for the learned policy (stubs)."""

from __future__ import annotations


def reward_a(forecast_error: float, staleness_days: float, synced: bool) -> float:
    """Return reward variant A for one zone on one day."""
    raise NotImplementedError


def reward_b(forecast_error: float, staleness_days: float, synced: bool) -> float:
    """Return reward variant B for one zone on one day."""
    raise NotImplementedError

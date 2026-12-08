"""Signed zero-crossing controller with pluggable geometric anchor and response calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .session import EmpressError


@dataclass
class ZeroCrossingController:
    """Per-channel signed zero-crossing search with bounded residual around an optional anchor.

    Advance from the current applied position. Only a confirmed signed-zero crossing
    reverses direction and halves step power. Same-side readings preserve direction and power.
    Uncertain or invalid readings leave controller state unchanged.
    """

    previous_error: np.ndarray
    direction: np.ndarray
    power: np.ndarray
    crossings: np.ndarray
    anchor: np.ndarray
    total_bound: float = 0.15
    residual_bound: float = 0.15
    min_power: float = 0.0025

    @classmethod
    def start(
        cls,
        initial_error: np.ndarray | list[float],
        initial_power: np.ndarray | list[float] | float,
        response_sign: np.ndarray | list[float] | float,
        anchor: np.ndarray | list[float] | None = None,
        total_bound: float = 0.15,
        residual_bound: float = 0.15,
        min_power: float = 0.0025,
        valid: np.ndarray | list[bool] | bool = True,
    ) -> "ZeroCrossingController":
        err = np.asarray(initial_error, dtype=np.float64).copy()
        pwr = np.broadcast_to(np.asarray(initial_power, dtype=np.float64), err.shape).copy()
        rsign = np.broadcast_to(np.asarray(response_sign, dtype=np.float64), err.shape).copy()
        anc = (
            np.zeros_like(err)
            if anchor is None
            else np.asarray(anchor, dtype=np.float64).copy()
        )
        valid_mask = np.broadcast_to(np.asarray(valid, dtype=bool), err.shape).copy()

        if err.ndim != 1 or anc.shape != err.shape:
            raise EmpressError("Controller arrays must be 1D with matching length")
        if not np.isfinite(err[valid_mask]).all() or not np.isfinite(pwr).all() or not np.isfinite(anc).all():
            raise EmpressError("Controller inputs must be finite")
        if np.any(pwr <= 0):
            raise EmpressError("Initial step power must be strictly positive")
        if not np.isin(rsign[valid_mask], [-1.0, 1.0]).all():
            raise EmpressError("Verified response_sign (+1 or -1) required for all valid channels")

        direction = np.zeros_like(err)
        direction[valid_mask] = -np.sign(err[valid_mask]) * rsign[valid_mask]
        return cls(
            previous_error=err,
            direction=direction,
            power=pwr,
            crossings=np.zeros(err.shape, dtype=int),
            anchor=anc,
            total_bound=float(total_bound),
            residual_bound=float(residual_bound),
            min_power=float(min_power),
        )

    def propose(self, current: np.ndarray | list[float], active_mask: np.ndarray | list[bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute bounded next positions from current applied values."""
        cur = np.asarray(current, dtype=np.float64)
        if cur.shape != self.previous_error.shape or not np.isfinite(cur).all():
            raise EmpressError("Current applied position vector shape/value invalid")
        active = np.ones(cur.shape, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)

        raw = cur.copy()
        raw[active] = cur[active] + self.direction[active] * self.power[active]

        lo = np.maximum(-self.total_bound, self.anchor - self.residual_bound)
        hi = np.minimum(self.total_bound, self.anchor + self.residual_bound)
        clamped = np.round(np.clip(raw, lo, hi), 4)
        limited = np.abs(clamped - np.round(raw, 4)) > 5e-5
        return clamped, limited

    def observe(
        self,
        signed_error: np.ndarray | list[float],
        valid: np.ndarray | list[bool] | bool = True,
        repeats: np.ndarray | list[list[float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update direction and power from observed signed errors.

        If `repeats` (shape 2 x C) is given, any apparent crossing where the two independent
        repeats disagree on sign is held as uncertain rather than halving step power on noise.
        Returns (crossed_mask, effective_valid_mask).
        """
        err = np.asarray(signed_error, dtype=np.float64)
        eff_valid = np.broadcast_to(np.asarray(valid, dtype=bool), self.previous_error.shape).copy()
        if err.shape != self.previous_error.shape:
            raise EmpressError("Observed error vector shape mismatch")
        if not np.isfinite(err[eff_valid]).all():
            raise EmpressError("Valid observed errors must be finite")

        apparent_cross = eff_valid & (self.previous_error * err < 0.0)
        if repeats is not None:
            rep_arr = np.asarray(repeats, dtype=np.float64)
            if rep_arr.ndim != 2 or rep_arr.shape[0] < 2 or rep_arr.shape[1] != err.shape[0]:
                raise EmpressError(f"Expected repeats shape (>=2, {err.shape[0]}), got {rep_arr.shape}")
            rep_signs = np.sign(rep_arr)
            target_sign = np.sign(err)
            agree = np.all(rep_signs == target_sign[None, :], axis=0)
            eff_valid &= ~apparent_cross | agree

        crossed = eff_valid & (self.previous_error * err < 0.0)
        self.direction[crossed] *= -1.0
        self.power[crossed] = np.maximum(self.power[crossed] * 0.5, self.min_power)
        self.crossings[crossed] += 1
        self.previous_error[eff_valid] = err[eff_valid]
        self.direction[eff_valid & (err == 0.0)] = 0.0
        return crossed, eff_valid

    def converged(self, active_mask: np.ndarray | list[bool] | None = None) -> bool:
        """True if every active channel is at exact zero or reached min_power after at least one crossing."""
        active = (
            np.ones(self.previous_error.shape, dtype=bool)
            if active_mask is None
            else np.asarray(active_mask, dtype=bool)
        )
        if not active.any():
            return False
        at_floor = (self.crossings > 0) & (self.power <= self.min_power + 1e-12)
        at_zero = self.direction == 0.0
        return bool(np.all((at_floor | at_zero)[active]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_error": self.previous_error.tolist(),
            "direction": self.direction.tolist(),
            "power": self.power.tolist(),
            "crossings": self.crossings.tolist(),
            "anchor": self.anchor.tolist(),
            "total_bound": self.total_bound,
            "residual_bound": self.residual_bound,
            "min_power": self.min_power,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZeroCrossingController":
        return cls(
            previous_error=np.asarray(data["previous_error"], dtype=np.float64),
            direction=np.asarray(data["direction"], dtype=np.float64),
            power=np.asarray(data["power"], dtype=np.float64),
            crossings=np.asarray(data["crossings"], dtype=int),
            anchor=np.asarray(data["anchor"], dtype=np.float64),
            total_bound=float(data["total_bound"]),
            residual_bound=float(data["residual_bound"]),
            min_power=float(data["min_power"]),
        )


def compute_response_calibration(
    constant_pos: np.ndarray | list[float],
    constant_neg: np.ndarray | list[float],
    diff_pos: np.ndarray | list[float],
    diff_neg: np.ndarray | list[float],
    probe_amp: float,
    channel_defs: list[dict[str, Any]],
    active_mask: np.ndarray | list[bool] | None = None,
    min_gain: float = 0.01,
) -> dict[str, Any]:
    """Compute per-channel own optical gain, cross-endpoint leakage, and verified response sign (+1/-1)."""
    if probe_amp <= 0:
        raise EmpressError("probe_amp must be positive")
    span = 2.0 * float(probe_amp)
    const_gain = (np.asarray(constant_pos, dtype=np.float64) - np.asarray(constant_neg, dtype=np.float64)) / span
    diff_gain = (np.asarray(diff_pos, dtype=np.float64) - np.asarray(diff_neg, dtype=np.float64)) / span

    n = len(channel_defs)
    active = np.ones(n, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
    own = np.zeros(n, dtype=np.float64)
    leak = np.zeros(n, dtype=np.float64)
    for k, ch in enumerate(channel_defs):
        if ch["end"] is None:
            own[k] = const_gain[k]
            leak[k] = 0.0
        elif ch["end"] == 0:
            own[k] = 0.5 * (const_gain[k] + diff_gain[k])
            leak[k] = 0.5 * (const_gain[k] - diff_gain[k])
        else:
            own[k] = 0.5 * (const_gain[k] - diff_gain[k])
            leak[k] = 0.5 * (const_gain[k] + diff_gain[k])

    valid = active & np.isfinite(own) & (np.abs(own) > float(min_gain))
    signs = np.where(valid, np.sign(own), 0.0)
    return {
        "probe_amp": float(probe_amp),
        "own_gain": own.tolist(),
        "cross_endpoint_gain": leak.tolist(),
        "constant_gain": const_gain.tolist(),
        "differential_gain": diff_gain.tolist(),
        "valid": valid.tolist(),
        "response_sign": signs.tolist(),
    }

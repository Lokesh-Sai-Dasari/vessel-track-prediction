"""Ways to guess where a ship will be `h` seconds after its last report."""
from __future__ import annotations

import numpy as np


def hold(t, x, y, sog, cog, h):
    """Assume it stops where it is (the floor any method has to beat)."""
    return x[-1], y[-1]


def dead_reckoning(t, x, y, sog, cog, h):
    """Straight line at the speed and course the ship itself last reported."""
    return x[-1] + sog[-1] * np.sin(cog[-1]) * h, y[-1] + sog[-1] * np.cos(cog[-1]) * h


def kalman_cv_state(t, x, y, sog, cog, q=0.08, r=20.0, rv=0.4):
    """Constant-velocity Kalman filter that fuses two sensors per report.

    State is (x, y, vx, vy). Each report gives a GPS position (noise `r` metres) and
    the ship's own speed and course, turned into a velocity (noise `rv` m/s). `q` is
    how much the true velocity may wander per second (m/s^2). Using both means a
    noisy course at low speed is smoothed by the positions, and the positions do not
    have to rediscover the velocity from scratch.
    """
    v = np.c_[sog * np.sin(cog), sog * np.cos(cog)]
    s = np.array([x[0], y[0], v[0, 0], v[0, 1]])
    P = np.diag([r ** 2, r ** 2, rv ** 2, rv ** 2])
    R = np.diag([r ** 2, r ** 2, rv ** 2, rv ** 2])
    for k in range(1, len(t)):
        dt = max(t[k] - t[k - 1], 1e-3)
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        s = F @ s
        P = F @ P @ F.T + G @ G.T * q ** 2
        z = np.array([x[k], y[k], v[k, 0], v[k, 1]])
        K = P @ np.linalg.inv(P + R)          # measurement matrix is the identity
        s = s + K @ (z - s)
        P = (np.eye(4) - K) @ P
    return s


def kalman_cv(t, x, y, sog, cog, h):
    s = kalman_cv_state(t, x, y, sog, cog)
    return s[0] + s[2] * h, s[1] + s[3] * h


def turn_rate(t, cog, sog=None, window_s=180.0, min_speed=2.0):
    """Rate of course change (rad/s): least-squares slope of the unwrapped course over
    the last few minutes. Course is meaningless for a ship barely moving, so slow
    reports are ignored."""
    m = t >= t[-1] - window_s
    if sog is not None:
        m &= sog >= min_speed
    tt, cc = t[m], np.unwrap(cog[m])
    if len(tt) < 4 or np.ptp(tt) < 30:
        return 0.0
    return float(np.polyfit(tt - tt.mean(), cc, 1)[0])


def kalman_turn(t, x, y, sog, cog, h, max_rate=np.radians(1.0)):
    """Kalman speed plus a constant turn rate: the ship keeps curving the way it has
    been curving (capped at 1 degree per second, beyond that the estimate is noise)."""
    s = kalman_cv_state(t, x, y, sog, cog)
    v = np.hypot(s[2], s[3])
    heading = np.arctan2(s[2], s[3])
    w = float(np.clip(turn_rate(t, cog, sog), -max_rate, max_rate))
    if abs(w) < 1e-5:
        return s[0] + s[2] * h, s[1] + s[3] * h
    # arc of radius v / w
    return (s[0] + v / w * (np.cos(heading) - np.cos(heading + w * h)),
            s[1] + v / w * (np.sin(heading + w * h) - np.sin(heading)))


METHODS = {"hold position": hold, "dead reckoning (reported speed/course)": dead_reckoning,
           "Kalman filter, straight line": kalman_cv, "Kalman filter + turn rate": kalman_turn}

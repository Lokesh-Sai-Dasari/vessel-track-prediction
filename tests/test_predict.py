import numpy as np
import pandas as pd

from vtrack.ais import clean, split_tracks
from vtrack.predict import METHODS, dead_reckoning, kalman_cv, kalman_turn, turn_rate


def straight(n=30, v=5.0, heading=np.radians(45)):
    t = np.arange(n) * 10.0
    return t, v * np.sin(heading) * t, v * np.cos(heading) * t, np.full(n, v), np.full(n, heading)


def test_straight_line_methods_agree():
    t, x, y, sog, cog = straight()
    ex, ey = x[-1] + 5 * np.sin(np.radians(45)) * 600, y[-1] + 5 * np.cos(np.radians(45)) * 600
    for fn in (dead_reckoning, kalman_cv, kalman_turn):
        px, py = fn(t, x, y, sog, cog, 600)
        assert np.hypot(px - ex, py - ey) < 30, fn.__name__


def test_turn_model_follows_a_circle():
    w, v, R = np.radians(0.5), 5.0, 5.0 / np.radians(0.5)
    t = np.arange(40) * 10.0
    th = w * t
    x, y = R * (1 - np.cos(th)), R * np.sin(th)
    sog, cog = np.full_like(t, v), th
    assert abs(turn_rate(t, cog) - w) < 1e-6
    h = 300.0
    ex, ey = R * (1 - np.cos(th[-1] + w * h)), R * np.sin(th[-1] + w * h)
    e_turn = np.hypot(*(np.array(kalman_turn(t, x, y, sog, cog, h)) - [ex, ey]))
    e_line = np.hypot(*(np.array(kalman_cv(t, x, y, sog, cog, h)) - [ex, ey]))
    assert e_turn < 60 < e_line


def test_tracks_split_on_gaps_and_bad_values():
    n = 25
    rows = {"MMSI": [366000001] * (2 * n), "LAT": np.r_[np.linspace(37, 37.01, n), np.linspace(37.2, 37.21, n)],
            "LON": [-76.0] * (2 * n), "SOG": [5.0] * (2 * n), "COG": [0.0] * (2 * n),
            "VesselType": [70] * (2 * n), "t": np.r_[np.arange(n) * 10.0, 5000 + np.arange(n) * 10.0]}
    df = pd.DataFrame(rows)
    df.loc[3, "SOG"] = 102.3                     # "not available" code is dropped
    tracks = split_tracks(clean(df), min_points=20)
    assert len(tracks) == 2 and len(tracks[0].t) == n - 1


def test_all_methods_registered():
    assert len(METHODS) == 4

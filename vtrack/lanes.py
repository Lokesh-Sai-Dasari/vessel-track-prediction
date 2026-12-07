"""Learn shipping lanes from past traffic and use them to forecast turns.

Ships in a bay rarely turn at random: they follow dredged channels, so a ship at a
given spot heading a given way will usually do what earlier ships did there. This
model stores, for every past report, where that ship was `h` seconds later
(expressed relative to its own heading and speed). To forecast, it finds past
reports near the same spot with a similar heading and replays their median path.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _rot(dx, dy, heading):
    """World (east, north) displacement -> (along-track, cross-track) for a ship on `heading`."""
    return dx * np.sin(heading) + dy * np.cos(heading), dx * np.cos(heading) - dy * np.sin(heading)


def _unrot(along, cross, heading):
    return along * np.sin(heading) + cross * np.cos(heading), along * np.cos(heading) - cross * np.sin(heading)


class LaneModel:
    def __init__(self, tracks, horizons, min_speed=1.5, step_s=60):
        self.models = {}
        for h in horizons:
            pts, rel = [], []
            for tr in tracks:
                nxt = -np.inf
                for i in range(len(tr.t)):
                    if tr.t[i] < nxt or tr.sog[i] < min_speed:
                        continue
                    k = np.searchsorted(tr.t, tr.t[i] + h)
                    if k >= len(tr.t) or tr.t[k] - tr.t[k - 1] > 120:
                        continue
                    a = (tr.t[i] + h - tr.t[k - 1]) / (tr.t[k] - tr.t[k - 1])
                    fx = tr.x[k - 1] + a * (tr.x[k] - tr.x[k - 1]) - tr.x[i]
                    fy = tr.y[k - 1] + a * (tr.y[k] - tr.y[k - 1]) - tr.y[i]
                    al, cr = _rot(fx, fy, tr.cog[i])
                    # store the path per metre travelled at the reported speed
                    pts.append((tr.x[i], tr.y[i], np.sin(tr.cog[i]), np.cos(tr.cog[i])))
                    rel.append((al / (tr.sog[i] * h), cr / (tr.sog[i] * h)))
                    nxt = tr.t[i] + step_s
            pts, rel = np.array(pts), np.array(rel)
            self.models[h] = (cKDTree(pts[:, :2]) if len(pts) else None, pts, rel)

    def predict(self, x, y, sog, cog, h, radius=400.0, max_heading_deg=25.0, min_neighbours=5):
        tree, pts, rel = self.models[h]
        if tree is None or sog < 1.0:
            return None
        idx = tree.query_ball_point((x, y), radius)
        if len(idx) < min_neighbours:
            return None
        idx = np.array(idx)
        cosd = pts[idx, 2] * np.sin(cog) + pts[idx, 3] * np.cos(cog)
        idx = idx[cosd >= np.cos(np.radians(max_heading_deg))]
        if len(idx) < min_neighbours:
            return None
        along, cross = np.median(rel[idx], axis=0) * sog * h
        dx, dy = _unrot(along, cross, cog)
        return x + dx, y + dy

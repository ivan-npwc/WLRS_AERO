# -*- coding: utf-8 -*-
"""
WLRS AERO: sex-age status of individual walruses, assigned by hand in the viewer (right click on
a walrus). The categories are those of the old R app (global.r, CATEGORIES): the class number of
a category is its position in that list, so the numbers mean the same as in the old app's labels.

<day>/Track/SexAge.json
  {"version": 1,
   "categories": ["UNK", "JUVENILE 1-5", ...],          class number = position
   "walruses": [{"id": 1,                               number of the entry (kept)
                 "group": "G01", "track": 132,          walrus (track) of Track/<group>.json; 0 = none
                 "cls": 3, "cat": "F 10-15",
                 "at": {"S1004571": [0.51234, 0.45678], ...},   a point on the walrus (0..1 of the
                                                        photo) on up to 13 of its photos
                 "time": "2026-12-08T19:30:05"}]}

The walrus numbers of a group change whenever its tracks are built again (after Predict, after
Find groups). So every walrus also keeps points on some of its photos; when the tracks of a group
are built, remap() finds each walrus again by these points (the new track that holds most of
them) and moves it to its new group and number.
"""
import json
import os
import threading
import time

import cv2

import winfs                                # app folder (on the path of the servers)
import numpy as np

import predict_aero as pa
import track_aero as ta

# the old app's categories, in its order (global.r: "New categories are ALWAYS appended at the END")
CATEGORIES = ["UNK", "JUVENILE 1-5", "F 6-9", "F 10-15", "F 15", "M 6-9", "M 10-15", "M 15",
              "Calf", "1", "2", "3", "4-5"]
FILE = "SexAge.json"
MAX_POINTS = 12                     # photos of a track that keep a point of the walrus (+ the clicked one)
LOCK = threading.Lock()             # the viewer's requests come in threads


def path(day_dir, track_dir="Track"):
    return os.path.join(day_dir, track_dir, FILE)


def load(day_dir, track_dir="Track"):
    try:
        with open(path(day_dir, track_dir), encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d.get("walruses"), list):
            return d
    except (OSError, ValueError):
        pass
    return {"version": 1, "categories": CATEGORIES, "walruses": []}


def save(day_dir, d, track_dir="Track"):
    p = path(day_dir, track_dir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    d["version"], d["categories"] = 1, CATEGORIES
    tmp = p + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    winfs.replace(tmp, p)               # never a half-written file


def inner_point(poly):
    """A point well inside a mask (Nx2 px): the one farthest from its edge."""
    x0, y0 = np.floor(poly.min(0)).astype(int) - 2
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 2
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x + x0), float(y + y0)


def track_points(day_dir, group, track, skip="", pred_dir="Predict", track_dir="Track"):
    """{frame: [x, y]}: a point of walrus `track` on up to MAX_POINTS of its photos, spread over the track."""
    try:
        with open(os.path.join(day_dir, track_dir, (group or "_") + ".json"), encoding="utf-8") as f:
            T = json.load(f)
    except (OSError, ValueError):
        return {}
    ks = [k for k, a in enumerate(T["ids"]) if a and track in a]
    if not ks:
        return {}
    n = min(MAX_POINTS, len(ks))
    pick = sorted({ks[int(round(i * (len(ks) - 1) / max(n - 1, 1)))] for i in range(n)})
    paths = {os.path.splitext(os.path.basename(p))[0]: p for p in pa.list_day_images(day_dir)}
    W, H, out = T["W"], T["H"], {}
    for k in pick:
        f = T["frames"][k]
        if f == skip or f not in paths:
            continue
        dets = ta.load_txt(os.path.join(day_dir, pred_dir, pa.out_stem(day_dir, paths[f]) + ".txt"), W, H)
        if not dets or len(dets) != T["ndet"][k]:
            continue                    # predicted again since the tracks were built
        poly = dets[T["ids"][k].index(track)][0]
        if poly is not None:
            x, y = inner_point(poly)
            out[f] = [round(x / W, 5), round(y / H, 5)]
    return out


def set_status(day_dir, group, track, frame, x, y, cls, wid=None, pred_dir="Predict", track_dir="Track"):
    """Give the walrus clicked at (x, y) (0..1) on photo `frame` the category cls (None: no status).
    track: its walrus number in the group (0: it has none). wid: its entry, when it has one already.
    Returns the whole file."""
    if cls is not None and not 0 <= cls < len(CATEGORIES):
        raise ValueError("bad category")
    if not (0 <= x <= 1 and 0 <= y <= 1) or not frame:
        raise ValueError("bad point")
    with LOCK:
        d = load(day_dir, track_dir)
        ws = d["walruses"]
        w = next((e for e in ws if wid is not None and e.get("id") == wid), None)
        if w is None and track:
            w = next((e for e in ws if e.get("group") == group and e.get("track") == track), None)
        if cls is None:
            if w is not None:
                ws.remove(w)
                save(day_dir, d, track_dir)
            return d
        at = {frame: [round(x, 5), round(y, 5)]}
        if track:
            at.update(track_points(day_dir, group, track, frame, pred_dir, track_dir))
        if w is None:
            w = {"id": max([e.get("id", 0) for e in ws] + [0]) + 1}
            ws.append(w)
        w.update(group=group, track=int(track or 0), cls=int(cls), cat=CATEGORIES[cls], at=at,
                 time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        save(day_dir, d, track_dir)
        return d


def remap(day_dir, group, res, dets, track_dir="Track"):
    """The tracks of `group` were just built (res = the Track json, dets = its detections per frame,
    polygons in px): give every walrus with points on these photos its new group and number.
    Returns how many entries changed."""
    p = path(day_dir, track_dir)
    if not os.path.exists(p):
        return 0
    with LOCK:
        d = load(day_dir, track_dir)
        kof = {f: k for k, f in enumerate(res["frames"])}
        W, H = res["W"], res["H"]
        boxes = {}
        changed = 0
        for w in d["walruses"]:
            votes, seen = {}, False
            for f, (x, y) in (w.get("at") or {}).items():
                k = kof.get(f)
                if k is None or not dets[k]:
                    continue
                seen = True
                if k not in boxes:
                    boxes[k] = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
                                         if q is not None else [1, 1, 0, 0] for q, _ in dets[k]])
                px, py = x * W, y * H
                b = boxes[k]
                for j in np.nonzero((b[:, 0] <= px) & (px <= b[:, 2]) & (b[:, 1] <= py) & (py <= b[:, 3]))[0]:
                    q = dets[k][j][0]
                    if cv2.pointPolygonTest(q.astype(np.float32), (float(px), float(py)), False) >= 0:
                        ids = res["ids"][k]
                        tid = ids[j] if ids and j < len(ids) else 0
                        if tid:
                            votes[tid] = votes.get(tid, 0) + 1
                        break
            if not seen:
                continue                # not on the photos of this group
            new = max(votes, key=lambda t: (votes[t], -t)) if votes else 0
            if w.get("group") != group or w.get("track") != new:
                w["group"], w["track"] = group, new
                changed += 1
        if changed:
            save(day_dir, d, track_dir)
        return changed

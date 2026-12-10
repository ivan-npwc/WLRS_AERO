# -*- coding: utf-8 -*-
"""
WLRS AERO: tracking of individual walruses through the frames of a group.
Only within a found group (one photo series from one hover point, see group_aero.py), on its
series frames (main zoom); never across groups.

Improved version of the old R script 05_TRACK_BODY_YOLO.r:
  * the camera moves between frames (usually 10-30 px, sometimes 400-900 px), so the
    global shift/rotation between two frames is estimated first from the detections
    themselves (vote on centroid shifts + RANSAC similarity) and the tracks are moved
    with it before matching;
  * a track may start on any frame (walruses coming into view), not only on the first;
  * a walrus missed on up to MAX_GAP frames keeps its track;
  * matching: greedy by polygon IoU >= 0.3 (as in the old script).

INPUT   <day>/Predict/<group>__<frame>.txt      (YOLO-seg, from predict_aero.py)
OUTPUT  <day>/Track/<group>.json
  {"group": "03", "W": 8000, "H": 6000,
   "frames": ["S1002247", ...],             frame names of the group, in order
   "ndet":   [702, 698, ...],               lines in each Predict .txt (-1 = not predicted)
   "ids":    [[track id of line 0, line 1, ...], ...]   per frame (0 = no track)
   "tracks": [[id, n_frames, first_k, last_k], ...]     sorted by n_frames, longest first
   "motion": [[a, b, tx, c, d, ty], ...]    frame k-1 -> k transform (identity for k=0)}

Usage:
  python track_aero.py D:\\WLRS\\CompositionSurveys\\20250920T1610AK_UA [--groups 08 09]
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the embedded Python does not add it
import predict_aero as pa  # noqa: E402
import winfs  # noqa: E402

IOU_THR = 0.30       # min polygon IoU to continue a track (same as the old script)
MAX_GAP = 2          # a track survives this many frames without a match
MIN_CONF_START = 0.5  # a new track starts only from a detection this confident
CELL = 512
# Size limit: a mask bigger than SIZE_MAX times the large walruses of its photo is not a walrus
# (patches of sea, surf, sand, tundra). Large walruses = the 90th percentile of the areas of the
# walruses with confidence >= SIZE_REF_CONF on that photo; real walruses stay below ~2x that.
# With fewer than SIZE_REF_MIN of them the photo has no size limit. The viewer does the same.
SIZE_MAX = 2.5
SIZE_REF_CONF = 0.5
SIZE_REF_MIN = 10


# ----------------------------------------------------------------------------- input
def image_size(path):
    """(W, H) from the JPEG/PNG header without decoding the image."""
    try:
        with open(path, "rb") as f:
            head = f.read(2)
            if head == b"\xff\xd8":                       # JPEG: walk the markers to SOFn
                while True:
                    b = f.read(1)
                    while b and b != b"\xff":
                        b = f.read(1)
                    while b == b"\xff":
                        b = f.read(1)
                    if not b:
                        break
                    m = b[0]
                    if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                        continue
                    ln = struct.unpack(">H", f.read(2))[0]
                    if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                        h, w = struct.unpack(">xHH", f.read(5))
                        return w, h
                    f.seek(ln - 2, 1)
            elif head == b"\x89P":
                f.seek(16)
                w, h = struct.unpack(">II", f.read(8))
                return w, h
    except (OSError, struct.error):
        pass
    im = pa.read_image(path)
    return (im.shape[1], im.shape[0]) if im is not None else (0, 0)


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def size_ref(areas, confs):
    """Area of the large walruses of a photo (see SIZE_MAX); 0 = too few walruses to tell."""
    a = np.asarray(areas, float)[np.asarray(confs, float) >= SIZE_REF_CONF]
    return float(np.percentile(a, 90)) if len(a) >= SIZE_REF_MIN else 0.0


def load_txt(path, W, H, size_max=SIZE_MAX):
    """-> list of (poly Nx2 frame px, conf) ; None if the file does not exist.
    Lines that are no walrus are (None, 0.0), so the numbering of the lines is kept: too short,
    or (size_max, 0 = no limit) a mask over size_max times the large walruses of the photo."""
    if not os.path.exists(path):
        return None
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if not v:
                continue                     # blank lines are not counted (same as the viewer)
            if len(v) < 7:
                out.append((None, 0.0))      # keep line numbering
                continue
            xy = [float(x) for x in v[1:]]
            conf = xy.pop() if len(xy) % 2 else 1.0
            out.append((np.array(xy).reshape(-1, 2) * [W, H], conf))
    if size_max:
        idx = [i for i, (q, c) in enumerate(out) if q is not None]
        areas = [poly_area(out[i][0]) for i in idx]
        ref = size_ref(areas, [out[i][1] for i in idx])
        if ref:
            for i, a in zip(idx, areas):
                if a > size_max * ref:
                    out[i] = (None, 0.0)
    return out


def group_frames(day_dir):
    """{group: [image paths in order]} for one day ('' = photos directly in the day folder)."""
    groups = {}
    for p in pa.list_day_images(day_dir):
        rel = os.path.relpath(p, day_dir).replace("\\", "/").split("/")
        groups.setdefault(rel[0] if len(rel) >= 2 else "", []).append(p)
    return groups


# ----------------------------------------------------------------------------- geometry
def _box(p):
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _iou(a, b, f=0.25):
    lo = np.floor(np.minimum(a.min(0), b.min(0))) - 1
    hi = np.ceil(np.maximum(a.max(0), b.max(0))) + 1
    w = int((hi[0] - lo[0]) * f) + 2; h = int((hi[1] - lo[1]) * f) + 2
    ma = np.zeros((h, w), np.uint8); mb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.round((a - lo) * f).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((b - lo) * f).astype(np.int32)], 1)
    i = float(np.count_nonzero(ma & mb))
    u = float(np.count_nonzero(ma | mb))
    return i / u if u else 0.0


def _warp(p, M):
    return p @ M[:, :2].T + M[:, 2]


def estimate_motion(ca, cb, wa=None, size=None):
    """Global similarity transform frame A -> frame B from detection centroids.
    ca, cb: (n,2) centroids; size: typical walrus length (px). Returns (2x3 matrix, n_inliers)."""
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    if len(ca) < 3 or len(cb) < 3:
        return I, 0
    if wa is not None and len(ca) > 600:
        keep = np.argsort(-wa)[:600]
        ca = ca[keep]
    size = size or 300.0
    R = 2500.0
    d = (cb[None, :, :] - ca[:, None, :]).reshape(-1, 2)
    d = d[(np.abs(d[:, 0]) < R) & (np.abs(d[:, 1]) < R)]
    if not len(d):
        return I, 0
    binw = max(8.0, size / 12.0)
    nb = int(2 * R / binw) + 1
    hist, _, _ = np.histogram2d(d[:, 0], d[:, 1], bins=nb, range=[[-R, R], [-R, R]])
    hist = cv2.GaussianBlur(hist.astype(np.float32), (5, 5), 1.0)
    iy = np.unravel_index(int(hist.argmax()), hist.shape)
    d0 = np.array([-R + (iy[0] + 0.5) * binw, -R + (iy[1] + 0.5) * binw])
    # pairs that agree with the coarse shift: nearest B to each shifted A, mutual
    pa_ = ca + d0
    D = np.hypot(pa_[:, None, 0] - cb[None, :, 0], pa_[:, None, 1] - cb[None, :, 1])
    j = D.argmin(1)
    i_back = D.argmin(0)
    ok = (D[np.arange(len(ca)), j] < size * 0.35) & (i_back[j] == np.arange(len(ca)))
    if ok.sum() < 6:
        M = I.copy(); M[:, 2] = d0
        return M, int(ok.sum())
    M, inl = cv2.estimateAffinePartial2D(ca[ok].astype(np.float32), cb[j[ok]].astype(np.float32),
                                         method=cv2.RANSAC, ransacReprojThreshold=size * 0.15,
                                         maxIters=2000, confidence=0.995)
    if M is None:
        M = I.copy(); M[:, 2] = d0
        return M, int(ok.sum())
    return M.astype(np.float64), int(inl.sum())


# ----------------------------------------------------------------------------- tracking
def track_group(dets_per_frame, iou_thr=IOU_THR, max_gap=MAX_GAP, min_conf_start=MIN_CONF_START):
    """dets_per_frame: list (per frame) of None (not predicted) or list of (poly, conf).
    Returns (ids per frame, tracks [[id, n, first, last]], motion per frame)."""
    nf = len(dets_per_frame)
    ids = [None if d is None else [0] * len(d) for d in dets_per_frame]
    motion = [[1, 0, 0, 0, 1, 0]] * nf
    active = []          # dicts: id, poly (in coords of the current frame), miss
    tracks = {}          # id -> [n, first, last]
    next_id = 1
    prev = None          # (centroids, confs) of the last predicted frame
    for k, dets in enumerate(dets_per_frame):
        if dets is None:
            for t in active:
                t["miss"] += 1
            active = [t for t in active if t["miss"] <= max_gap]
            continue
        valid = [j for j, (p, c) in enumerate(dets) if p is not None and len(p) >= 3]
        cent = np.array([dets[j][0].mean(0) for j in valid]) if valid else np.zeros((0, 2))
        conf = np.array([dets[j][1] for j in valid]) if valid else np.zeros(0)
        lens = [max(cv2.minAreaRect(dets[j][0].astype(np.float32))[1]) for j in valid]
        size = float(np.median(lens)) if lens else 300.0
        if prev is not None and active:
            sel_a = prev[1] >= 0.5 if (prev[1] >= 0.5).sum() >= 20 else np.ones(len(prev[1]), bool)
            sel_b = conf >= 0.5 if (conf >= 0.5).sum() >= 20 else np.ones(len(conf), bool)
            M, _ = estimate_motion(prev[0][sel_a], cent[sel_b], prev[1][sel_a], size)
            motion[k] = [float(x) for x in M.reshape(-1)]
            for t in active:
                t["poly"] = _warp(t["poly"], M)
        # candidate pairs (track, detection) via a grid of the detections
        grid = {}
        boxes, areas = {}, {}
        for j in valid:
            b = _box(dets[j][0]); boxes[j] = b
            areas[j] = abs(cv2.contourArea(dets[j][0].astype(np.float32)))
            for c in pa._cells(b, CELL):
                grid.setdefault(c, []).append(j)
        pairs = []
        for ti, t in enumerate(active):
            tb = _box(t["poly"])
            ta_ = abs(cv2.contourArea(t["poly"].astype(np.float32)))
            for j in {j for c in pa._cells(tb, CELL) for j in grid.get(c, ())}:
                b = boxes[j]
                ib = (min(tb[2], b[2]) - max(tb[0], b[0])) * (min(tb[3], b[3]) - max(tb[1], b[1]))
                # IoU <= box intersection / larger polygon: skip pairs that cannot reach the threshold
                if min(tb[2], b[2]) <= max(tb[0], b[0]) or ib < iou_thr * max(ta_, areas[j]):
                    continue
                v = _iou(t["poly"], dets[j][0])
                if v >= iou_thr:
                    pairs.append((v, ti, j))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for v, ti, j in pairs:
            if ti in used_t or j in used_d:
                continue
            used_t.add(ti); used_d.add(j)
            t = active[ti]
            t["poly"] = dets[j][0]; t["miss"] = 0
            ids[k][j] = t["id"]
            tr = tracks[t["id"]]; tr[0] += 1; tr[2] = k
        for ti, t in enumerate(active):
            if ti not in used_t:
                t["miss"] += 1
        active = [t for t in active if t["miss"] <= max_gap]
        for j in valid:
            if j not in used_d and dets[j][1] >= min_conf_start:
                tid = next_id; next_id += 1
                active.append({"id": tid, "poly": dets[j][0], "miss": 0})
                tracks[tid] = [1, k, k]
                ids[k][j] = tid
        prev = (cent, conf)
    # renumber: longest tracks first -> small ids for the interesting ones
    order = sorted(tracks, key=lambda t: (-tracks[t][0], tracks[t][1], t))
    new = {old: i + 1 for i, old in enumerate(order)}
    ids = [None if a is None else [new.get(x, 0) for x in a] for a in ids]
    out = [[new[t], tracks[t][0], tracks[t][1], tracks[t][2]] for t in order]
    return ids, out, motion


def track_day_group(day_dir, group, paths=None, pred_dir="Predict", out_dir="Track", log=None):
    """Track one group of one day and write <day>/Track/<group>.json. Returns the summary dict."""
    if paths is None:
        paths = group_frames(day_dir).get(group, [])
    if not paths:
        return None
    W, H = image_size(paths[0])
    dets, frames, ndet = [], [], []
    for p in paths:
        d = load_txt(os.path.join(day_dir, pred_dir, pa.out_stem(day_dir, p) + ".txt"), W, H)
        dets.append(d)
        frames.append(os.path.splitext(os.path.basename(p))[0])
        ndet.append(-1 if d is None else len(d))
    t0 = time.time()
    ids, tracks, motion = track_group(dets)
    res = {"group": group, "W": W, "H": H, "frames": frames, "ndet": ndet, "ids": ids, "tracks": tracks,
           "motion": [[round(x, 5) for x in m] for m in motion],
           "params": {"iou": IOU_THR, "max_gap": MAX_GAP, "min_conf_start": MIN_CONF_START, "size_max": SIZE_MAX}}
    od = os.path.join(day_dir, out_dir)
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, (group or "_") + ".json")
    tmp = out + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, separators=(",", ":"))
    winfs.replace(tmp, out)
    try:                       # walruses with a sex-age status get their new numbers (Track/SexAge.json)
        import sexage_aero as sx
        n = sx.remap(day_dir, group, res, dets, track_dir=out_dir)
        if n and log:
            log("sex-age status: %d walrus%s of %s found again in the new tracks" % (n, "es" if n > 1 else "", group))
    except Exception as e:     # never lose the tracks for this
        if log:
            log("sex-age status not updated: %s" % e)
    if log:
        multi = sum(1 for t in tracks if t[1] > 1)
        log("tracks %s/%s: %d frames, %d tracks (%d on 2+ frames), %.1fs" % (
            os.path.basename(day_dir), group or "-", sum(1 for n in ndet if n >= 0), len(tracks), multi,
            time.time() - t0))
    return res


def main():
    ap = argparse.ArgumentParser(description="WLRS AERO: track individual walruses through a group of frames. "
                                 "Walruses are tracked only within a found group (photo series from one point, "
                                 "group_aero.py); a day without Groups.json is grouped first.")
    ap.add_argument("days", nargs="+", help="day folders")
    ap.add_argument("--groups", nargs="*", help="only these groups (default: all)")
    a = ap.parse_args()
    import group_aero as ga                     # here: group_aero imports this module
    for day in a.days:
        if ga.load_groups(day) is None:
            ga.group_day(day, log=print)
        for g, paths in sorted(ga.day_groups(day, series_only=True).items()):
            if not g or (a.groups and g not in a.groups):
                continue
            track_day_group(day, g, paths, log=print)


if __name__ == "__main__":
    main()

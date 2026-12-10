# -*- coding: utf-8 -*-
"""
WLRS AERO: split the photos of a day into groups automatically.

A group is one photo series taken from one point: the drone hangs over the walruses and
takes photos every few seconds (e.g. 150 telephoto frames, then a few wide-angle overview
frames), then flies to the next point.
  - Hover points come from the GPS of the photos (EXIF): while the drone hangs, neighbouring
    photos are a few centimetres apart; while it flies, metres. Small moves of the drone
    (closer than POINT_R) stay the same point. Photos taken while flying are in no group.
  - Within a point, two neighbouring photos (in time order) are in the same group if the zoom
    (EXIF focal length) is the same, the pause is short and the views overlap: by matching
    the images (SIFT points on a 1/8 size copy) or, where that fails (sand, surf, blur), by
    matching the predicted walrus masks. So the telephoto series and the overview of a point
    are two groups (same point number), and turning the camera away starts a new group.
  - A single bad frame (blur) does not break a series: a frame is also compared with the one
    before its neighbour.
  - Only series with walruses (predicted) are groups; series of empty sand, sea or sky are not.
    Without predictions all series are kept. Without GPS the images and masks decide alone.

The photos stay where they are. The groups are saved to <day>/Groups.json; the viewer,
the Group prediction button and the walrus tracks (Track/<group>.json) use them.
Without Groups.json the folders are the groups, as before.

  python group_aero.py D:\\WLRS\\CompositionSurveys\\20250916T2138AK_UA [more days]
"""
import argparse
import datetime as dt
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict_aero as pa  # noqa: E402
import track_aero as ta  # noqa: E402
import winfs  # noqa: E402

GROUPS_FILE = "Groups.json"
MAX_PAUSE_S = 30.0       # a longer pause between two photos starts a new group
MIN_OVERLAP = 0.3        # views overlapping less than this (share of the frame) start a new group
MIN_IMG_INLIERS = 20     # image matching: matched points that agree with one camera movement
MIN_MASK_INLIERS = 8     # mask matching: walruses that agree with one camera movement
FOCAL_TOL = 0.5          # mm
STILL_M = 3.0            # photos closer than this (metres, GPS) to the one before: the drone hangs
POINT_R = 12.0           # hover places closer than this (small moves of the drone): the same point
ALT_SHARE = 0.5          # photos lower than this share of the usual height of the day: taking off, landing
MIN_SERIES = 2           # a group has at least this many photos
WALRUS_CONF = 0.5        # walruses counted: predicted with at least this confidence
MIN_WALRUS_SHARE = 0.2   # a group needs walruses on at least this share of its photos


# ----------------------------------------------------------------------------- EXIF
def exif_info(path):
    """dict(time 'YYYY:MM:DD HH:MM:SS', focal mm, lat, lon, alt) from the JPEG Exif; {} if none.
    Reads only the start of the file (fast even for 30 MB photos)."""
    try:
        with open(path, "rb") as f:
            b = f.read(131072)
        i = 2
        while i + 4 < len(b) and b[i] == 0xFF:
            mk, ln = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
            if mk == 0xE1 and b[i + 4:i + 10] == b"Exif\0\0":
                return _tiff(b[i + 10:i + 2 + ln])
            if mk == 0xDA:
                break
            i += 2 + ln
    except (OSError, struct.error, ValueError, IndexError):
        pass
    return {}


def _tiff(t):
    e = "<" if t[:2] == b"II" else ">"

    def ifd(off):
        n = struct.unpack(e + "H", t[off:off + 2])[0]
        out = {}
        for k in range(n):
            tag, typ, cnt, val = struct.unpack(e + "HHI4s", t[off + 2 + 12 * k: off + 14 + 12 * k])
            out[tag] = (typ, cnt, val)
        return out

    def rat(typ, cnt, val, idx=0):
        o = struct.unpack(e + "I", val)[0] + 8 * idx
        a, b_ = struct.unpack(e + ("ii" if typ == 10 else "II"), t[o:o + 8])
        return a / b_ if b_ else 0.0

    def asc(typ, cnt, val):
        s = val[:cnt] if cnt <= 4 else t[struct.unpack(e + "I", val)[0]:][:cnt]
        return s.split(b"\0")[0].decode("ascii", "replace").strip()

    r = {}
    try:
        i0 = ifd(struct.unpack(e + "I", t[4:8])[0])
        if 0x8769 in i0:
            ex = ifd(struct.unpack(e + "I", i0[0x8769][2])[0])
            if 0x9003 in ex:
                r["time"] = asc(*ex[0x9003])
            if 0x920A in ex:
                r["focal"] = round(rat(*ex[0x920A]), 2)
        if 0x8825 in i0:
            g = ifd(struct.unpack(e + "I", i0[0x8825][2])[0])
            dms = lambda v: rat(*v, 0) + rat(*v, 1) / 60 + rat(*v, 2) / 3600  # noqa: E731
            lat, lon = dms(g[2]), dms(g[4])
            r["lat"] = -lat if asc(*g[1]) == "S" else lat
            r["lon"] = -lon if asc(*g[3]) == "W" else lon
            if 6 in g:
                r["alt"] = round(rat(*g[6]), 1)
    except (KeyError, struct.error, ValueError, IndexError, ZeroDivisionError):
        pass
    return r


def _when(info):
    try:
        return dt.datetime.strptime(info["time"], "%Y:%m:%d %H:%M:%S")
    except (KeyError, ValueError):
        return None


# ----------------------------------------------------------------------------- matching
def _features(path):
    """SIFT points of a small grey copy -> (points in full-frame px, descriptors, (W, H), reduction)."""
    W, H = ta.image_size(path)
    red = 8 if W >= 6400 else 4 if W >= 3200 else 2 if W >= 1600 else 1
    flag = {8: cv2.IMREAD_REDUCED_GRAYSCALE_8, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
            2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 1: cv2.IMREAD_GRAYSCALE}[red]
    g = cv2.imdecode(np.fromfile(path, np.uint8), flag)
    if g is None:
        return None
    sx, sy = W / float(g.shape[1]), H / float(g.shape[0])
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    k, d = cv2.SIFT_create(nfeatures=2000).detectAndCompute(g, None)   # one per call: thread safe
    pts = np.array([x.pt for x in k], np.float32).reshape(-1, 2) * [sx, sy]
    return pts.astype(np.float32), d, (W, H), red


def _overlap(M, W, H):
    """Share of the smaller view covered by the other one (frame A moved with M onto frame B).
    For the same zoom: the share of the frame both photos show; a telephoto view inside a
    wide-angle view of the same place: 1."""
    c = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    wc = (c @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32)).astype(np.float32)
    try:
        a, _ = cv2.intersectConvexConvex(wc, c)
    except cv2.error:
        return 0.0
    s2 = float(M[0, 0] ** 2 + M[1, 0] ** 2)              # area scale of A in B
    return float(a) / (W * H * min(1.0, s2))


def match_images(fa, fb):
    """-> (overlap, inliers) of two frames by their SIFT points; (0, n) if they do not match."""
    if fa is None or fb is None:
        return 0.0, 0
    (pa_, da, (W, H), red), (pb, db, _, _) = fa, fb
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0.0, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < MIN_IMG_INLIERS:
        return 0.0, len(good)
    A = pa_[[g.queryIdx for g in good]]; B = pb[[g.trainIdx for g in good]]
    M, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4.0 * red,
                                         maxIters=3000, confidence=0.995)
    if M is None or inl is None or int(inl.sum()) < MIN_IMG_INLIERS:
        return 0.0, 0 if inl is None else int(inl.sum())
    s = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.15 < s < 6.0:                     # nonsense movement (zoom 9.8 <-> 35 mm is 3.6x)
        return 0.0, int(inl.sum())
    return _overlap(M, W, H), int(inl.sum())


def _walruses(day_dir, path, W, H):
    """Centroids, confidences and typical length of the confident predicted walruses; None if not predicted."""
    d = ta.load_txt(os.path.join(day_dir, "Predict", pa.out_stem(day_dir, path) + ".txt"), W, H)
    if d is None:
        return None
    d = [(q, c) for q, c in d if q is not None and c >= 0.5]
    if len(d) < 3:
        return np.zeros((0, 2)), np.zeros(0), 300.0
    lens = [max(cv2.minAreaRect(q.astype(np.float32))[1]) for q, c in d[:300]]
    return np.array([q.mean(0) for q, c in d]), np.array([c for q, c in d]), float(np.median(lens))


def match_masks(wa, wb, W, H):
    """-> (overlap, inliers) of two frames by their predicted walruses."""
    if wa is None or wb is None or len(wa[0]) < MIN_MASK_INLIERS or len(wb[0]) < MIN_MASK_INLIERS:
        return 0.0, 0
    M, n = ta.estimate_motion(wa[0], wb[0], wa[1], wb[2])
    if n < MIN_MASK_INLIERS:
        return 0.0, n
    return _overlap(M, W, H), n


def walrus_count(day_dir, path):
    """Number of confident predicted walruses on a photo (no oversized masks, see track_aero.SIZE_MAX);
    None if it is not predicted yet."""
    try:          # the size limit compares areas within the photo: the photo size does not matter
        d = ta.load_txt(os.path.join(day_dir, "Predict", pa.out_stem(day_dir, path) + ".txt"), 1, 1)
    except (OSError, ValueError):
        return None
    return None if d is None else sum(1 for q, c in d if q is not None and c >= WALRUS_CONF)


# ----------------------------------------------------------------------------- hover points (GPS)
def positions(infos):
    """Photo positions in metres (x east, y north) from the EXIF GPS; None if most photos have none.
    A photo without GPS gets the position of the photo before it."""
    ok = [i for i, x in enumerate(infos) if "lat" in x and "lon" in x]
    if not ok or len(ok) < 0.8 * len(infos):
        return None
    lat0, lon0 = infos[ok[0]]["lat"], infos[ok[0]]["lon"]
    c = math.cos(math.radians(lat0))
    P, last = [], (0.0, 0.0)
    for x in infos:
        if "lat" in x and "lon" in x:
            last = ((x["lon"] - lon0) * 111320.0 * c, (x["lat"] - lat0) * 111320.0)
        P.append(last)
    return np.array(P, float)


def hover_points(P, near_in_time=lambda a, b: True, low=None):
    """-> (hover point number per photo, -1 = taken while flying between points; point centres).
    P: positions in time order. near_in_time(a, b): no long pause between photos a and b.
    low[k]: photo k is taken far below the survey height (taking off, landing): not at a point."""
    n = len(P)
    step = np.full(n + 1, np.inf)               # step[k]: metres from photo k-1 to photo k
    if n > 1:
        step[1:n] = np.hypot(*(P[1:] - P[:-1]).T)
    runs, cur = [], None                        # runs of photos taken at the same place
    for k in range(n):
        if (step[k] >= STILL_M and step[k + 1] >= STILL_M) or (low is not None and low[k]):
            cur = None                          # far from both neighbours: flying
        elif cur is None or step[k] >= STILL_M:
            cur = [k]; runs.append(cur)
        else:
            cur.append(k)
    pts = []
    for r in runs:
        c = np.median(P[r], 0)
        p = pts[-1] if pts else None
        if p is not None and float(np.hypot(*(c - p["c"]))) < POINT_R and near_in_time(p["ks"][-1], r[0]):
            p["ks"] += list(range(p["ks"][-1] + 1, r[-1] + 1))      # a small move: same point
            p["still"] += r
            p["c"] = np.median(P[p["still"]], 0)
        else:
            pts.append(dict(ks=list(r), still=list(r), c=c))
    point = [-1] * n
    for i, p in enumerate(pts):
        for k in p["ks"]:
            point[k] = i
    return point, [p["c"] for p in pts]


# ----------------------------------------------------------------------------- grouping
def group_day(day_dir, log=None, progress=None, stop=None, threads=8, save=True):
    """Find the groups of one day and write <day>/Groups.json (save=False: only return it).
    Returns the dict, or None if there are no photos or it was stopped.
    progress(done, total) is called per photo."""
    log = log or (lambda m: None)
    t0 = time.time()
    paths = pa.list_day_images(day_dir)
    if not paths:
        return None
    infos = [exif_info(p) for p in paths]
    when = [_when(x) for x in infos]
    # time order when every photo has a time (names restart, folders...), else the name order
    order = sorted(range(len(paths)), key=lambda i: (when[i], i)) if all(when) else list(range(len(paths)))
    paths = [paths[i] for i in order]; infos = [infos[i] for i in order]; when = [when[i] for i in order]
    n = len(paths)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def near_in_time(a, b):
        return not (when[a] and when[b] and abs((when[b] - when[a]).total_seconds()) > MAX_PAUSE_S)

    alts = [x.get("alt") for x in infos]
    known_alt = [a for a in alts if a]
    alt_min = ALT_SHARE * float(np.median(known_alt)) if known_alt else 0.0
    low = [a is not None and a < alt_min for a in alts]
    P = positions(infos)
    point = hover_points(P, near_in_time, low)[0] if P is not None else None

    def same_take(a, b):
        if point is not None and (point[a] < 0 or point[a] != point[b]):
            return False
        if low[a] or low[b]:
            return False
        return near_in_time(a, b)

    links = [None] * n            # per photo: how it is linked to the photo before it
    feats, walr = {}, {}
    with ThreadPoolExecutor(threads) as ex:
        fut = {}

        def ask(k):
            if k < n and k not in fut:
                fut[k] = ex.submit(_features, paths[k])

        for k in range(min(n, 2 * threads)):
            ask(k)
        for k in range(n):
            if stop and stop():
                return None
            ask(k + 2 * threads)
            feats[k] = fut.pop(k).result()
            W, H = feats[k][2] if feats[k] is not None else ta.image_size(paths[k])

            def walruses(i):                    # masks are read only where the images do not match
                if i not in walr:
                    walr[i] = _walruses(day_dir, paths[i], W, H)
                return walr[i]

            info = None
            for j in (k - 1, k - 2):            # the photo before, or the one before it (bad frame)
                if j < 0 or not same_take(j, k):
                    continue
                ov, inl = match_images(feats[j], feats[k])
                how = "image"
                if ov < MIN_OVERLAP:
                    ov2, inl2 = match_masks(walruses(j), walruses(k), W, H)
                    if ov2 >= MIN_OVERLAP:
                        ov, inl, how = ov2, inl2, "masks"
                if ov >= MIN_OVERLAP:
                    parent[find(k)] = find(j)
                    info = dict(to=j, by=how, overlap=round(ov, 3), points=inl)
                    break
                if info is None:
                    info = dict(to=j, by="none", overlap=round(ov, 3), points=inl)
            links[k] = info
            for j in list(feats):
                if j < k - 2:
                    del feats[j]
            for j in list(walr):
                if j < k - 2:
                    del walr[j]
            if progress:
                progress(k + 1, n)
    # a single photo that matched nothing, between two photos of the same group: a bad frame of it
    size = {}
    for k in range(n):
        size[find(k)] = size.get(find(k), 0) + 1
    for k in range(1, n - 1):
        if size[find(k)] == 1 and find(k - 1) == find(k + 1) and same_take(k - 1, k) and same_take(k, k + 1):
            parent[k] = find(k - 1)
            links[k] = dict(links[k] or {}, by="between")
    # components in time order of their first photo
    comps, seen = [], {}
    for k in range(n):
        r = find(k)
        if r not in seen:
            seen[r] = len(comps); comps.append([])
        comps[seen[r]].append(k)
    # keep the series with walruses (and at least MIN_SERIES photos)
    wal = [walrus_count(day_dir, p) for p in paths]
    kept, dropped = [], []
    for c in comps:
        known = [wal[k] for k in c if wal[k] is not None]
        share = sum(1 for w in known if w > 0) / float(len(known)) if known else None
        if len(c) >= MIN_SERIES and (share is None or share >= MIN_WALRUS_SHARE):
            kept.append((c, known, share))
        else:
            dropped.append(c)
    focal = [x.get("focal") for x in infos]
    pnum, per_point = {}, {}                    # hover points with groups, numbered 1, 2, ...
    groups, gname = [], [""] * n
    for g, (ks, known, share) in enumerate(kept, 1):
        # the zoom of most photos of the group (the series); photos with another zoom: overview
        zs = {}
        for k in ks:
            zs[focal[k]] = zs.get(focal[k], 0) + 1
        main = max(zs, key=lambda z: (zs[z], z or 0))
        series = [k for k in ks if focal[k] is None or main is None or abs(focal[k] - main) <= FOCAL_TOL]
        wmain = [wal[k] for k in series if wal[k] is not None]
        lat = [infos[k]["lat"] for k in ks if "lat" in infos[k]]
        lon = [infos[k]["lon"] for k in ks if "lon" in infos[k]]
        al = [alts[k] for k in ks if alts[k]]
        if point is not None:               # G03 = the group of hover point 3; G03b = a 2nd one there
            p = pnum.setdefault(point[ks[0]], len(pnum) + 1)
            per_point[p] = per_point.get(p, 0) + 1
            name = "G%02d" % p + ("" if per_point[p] == 1 else "bcdefghijk"[min(per_point[p], 11) - 2])
        else:
            p, name = None, "G%02d" % g
        for k in ks:
            gname[k] = name
        groups.append(dict(
            name=name, n=len(ks), first=ks[0], last=ks[-1], point=p,
            focal=main, series=len(series), overview=len(ks) - len(series),
            walruses=int(np.median(wmain)) if wmain else None, walruses_max=max(wmain) if wmain else None,
            walrus_share=round(share, 2) if share is not None else None,
            start=infos[ks[0]].get("time", ""), end=infos[ks[-1]].get("time", ""),
            lat=round(float(np.mean(lat)), 6) if lat else None, lon=round(float(np.mean(lon)), 6) if lon else None,
            alt=round(float(np.median(al)), 1) if al else None))
    flying = sum(1 for k in range(n) if (point is not None and point[k] < 0) or low[k])
    out = dict(version=2, day=os.path.basename(day_dir), made=time.strftime("%Y-%m-%d %H:%M:%S"),
               gps=point is not None, predicted=sum(1 for w in wal if w is not None),
               frames=[os.path.relpath(p, day_dir).replace("\\", "/") for p in paths],
               group=gname, point=point, focal=focal, walruses=wal, groups=groups, links=links,
               ungrouped=dict(total=sum(1 for x in gname if not x), flying=flying),
               params=dict(max_pause_s=MAX_PAUSE_S, min_overlap=MIN_OVERLAP, min_img_inliers=MIN_IMG_INLIERS,
                           min_mask_inliers=MIN_MASK_INLIERS, focal_tol=FOCAL_TOL, still_m=STILL_M,
                           point_r=POINT_R, alt_share=ALT_SHARE, min_series=MIN_SERIES, walrus_conf=WALRUS_CONF,
                           min_walrus_share=MIN_WALRUS_SHARE))
    if save:
        tmp = os.path.join(day_dir, GROUPS_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        winfs.replace(tmp, os.path.join(day_dir, GROUPS_FILE))
    log("groups %s: %d photos -> %d groups at %d points (%s); not in a group: %d (%d flying/low), %.0fs" % (
        os.path.basename(day_dir), n, len(groups), len(pnum),
        ", ".join("%s %d%s" % (g["name"], g["series"], " +%d" % g["overview"] if g["overview"] else "")
                  for g in groups[:12])
        + (" ..." if len(groups) > 12 else ""), out["ungrouped"]["total"], flying, time.time() - t0))
    if not out["predicted"]:
        log("  (the day is not predicted: series without walruses could not be left out)")
    return out


def load_groups(day_dir):
    """The saved Groups.json of a day, or None."""
    try:
        with open(os.path.join(day_dir, GROUPS_FILE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def day_groups(day_dir, series_only=False):
    """{group name: [photo paths in order]} — the found groups (Groups.json) or else the folders.
    With Groups.json the photos in no group (taken while flying, no walruses, added later) are under "".
    series_only: without the overview photos (another zoom) of the groups — for the walrus tracks."""
    G = load_groups(day_dir)
    folders = ta.group_frames(day_dir)
    if not G:
        return folders
    known = {}
    gfocal = {g["name"]: g.get("focal") for g in G["groups"]}
    focal = G.get("focal") or [None] * len(G["frames"])
    for rel, g, f in zip(G["frames"], G["group"], focal):
        if series_only and g and f and gfocal.get(g) and abs(f - gfocal[g]) > FOCAL_TOL:
            g = None                                            # an overview photo: left out
        known[os.path.normcase(os.path.join(day_dir, *rel.split("/")))] = g
    out = {g["name"]: [] for g in G["groups"]}
    for ps in folders.values():
        for p in ps:
            g = known.get(os.path.normcase(p), "")
            if g is not None:
                out.setdefault(g, []).append(p)
    pos = {os.path.normcase(os.path.join(day_dir, *rel.split("/"))): i for i, rel in enumerate(G["frames"])}
    for g in out:
        out[g].sort(key=lambda p: pos.get(os.path.normcase(p), 1e9))
    return {g: ps for g, ps in out.items() if ps}


def main():
    ap = argparse.ArgumentParser(description="WLRS AERO: split the photos of days into groups (photo series).")
    ap.add_argument("days", nargs="+", help="day folders")
    ap.add_argument("--tracks", action="store_true", help="also build the walrus tracks of the new groups")
    a = ap.parse_args()
    for day in a.days:
        r = group_day(day, log=print)
        if r and a.tracks:
            for g, ps in day_groups(day, series_only=True).items():
                if g:
                    ta.track_day_group(day, g, ps, log=print)


if __name__ == "__main__":
    main()

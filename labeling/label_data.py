# -*- coding: utf-8 -*-
"""
WLRS AERO labelling: the labelling folder and its files (used by app\\wlrs_server.py for the
viewer's "To labelling" button and by label_server.py, the labelling program).

<ROOT>/Labeling/                          (ROOT = survey folder, e.g. D:\\WLRS\\CompositionSurveys)
  images/<day>__<group>__<frame>.JPG       copies of the photos to label
  prelabels/<day>__<group>__<frame>.txt    the model's prediction at copy time (start of the labelling)
  labels/<day>__<group>__<frame>.txt       the labels (YOLO-seg, class 0, polygons in 0..1)
  state.json                               per frame: finished ("done": checked by a person), which labels
                                           were drawn by hand ("hand"), deleted predictions ("deleted")
  .thumbs/                                 small pictures for the frame list

The survey folders themselves are only read, never changed.
"""
import json
import os
import shutil
import threading
import time

import winfs                         # app folder (on the path of both servers)

LABEL_DIR = "Labeling"
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
_lock = threading.Lock()


def lab_dir(root):
    return os.path.join(root, LABEL_DIR)


def sub(root, name):
    return os.path.join(root, LABEL_DIR, name)


def stem_of(day, out_stem):
    """<day>__<group>__<frame> (out_stem = <group>__<frame> as in Predict)."""
    return "%s__%s" % (day, out_stem)


def safe_stem(s):
    return bool(s) and "/" not in s and "\\" not in s and ".." not in s and ":" not in s


# ----------------------------------------------------------------------------- state
def load_state(root):
    p = os.path.join(lab_dir(root), "state.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(root, st):
    p = os.path.join(lab_dir(root), "state.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    winfs.replace(tmp, p)


def set_done(root, stem, done):
    set_info(root, stem, done=bool(done))


def set_info(root, stem, **kv):
    """Fields of a frame in state.json: done; hand (which lines of its labels file were drawn by hand,
    shown in their own colour); deleted (boxes x0 y0 x1 y1 in 0..1 of the predicted walruses deleted
    by the user: they are not shown again as hints)."""
    with _lock:
        st = load_state(root)
        e = st.setdefault(stem, {})
        e.update(kv)
        e["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_state(root, st)


# ----------------------------------------------------------------------------- label files
def read_polys(path, with_conf=False):
    """YOLO-seg txt -> list of [x1, y1, x2, y2, ...] in 0..1 (class ignored); with_conf ->
    list of (poly, conf or None). Missing file -> None."""
    if not os.path.exists(path):
        return None
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if len(v) < 7:
                continue
            xy = [float(x) for x in v[1:]]
            conf = xy.pop() if len(xy) % 2 else None
            out.append((xy, conf) if with_conf else xy)
    return out


def drop_too_big(pre):
    """A prediction [(poly in 0..1, conf)] without the masks too big to be a walrus (patches of sea,
    surf, sand, tundra): the size limit of the viewer, the tracks and the groups (app\\track_aero.py,
    SIZE_MAX). The pre-label file itself keeps them, as the Predict file. -> (kept, number left out)"""
    if not pre:
        return pre, 0
    import numpy as np
    import track_aero as ta             # app folder
    areas = [ta.poly_area(np.asarray(xy, float).reshape(-1, 2)) for xy, c in pre]
    ref = ta.size_ref(areas, [1.0 if c is None else c for xy, c in pre])   # areas in 0..1: same ratios
    if not ref:
        return pre, 0
    kept = [p for p, a in zip(pre, areas) if a <= ta.SIZE_MAX * ref]
    return kept, len(pre) - len(kept)


def write_polys(path, polys):
    """polys: list of [x1, y1, ...] in 0..1 -> YOLO-seg txt, class 0 (atomic write)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for p in polys:
            if len(p) >= 6:
                f.write("0 " + " ".join("%.6f" % min(1.0, max(0.0, float(v))) for v in p) + "\n")
    winfs.replace(tmp, path)


# ----------------------------------------------------------------------------- frames
def list_frames(root):
    """All frames in the labelling folder with their state."""
    idir = sub(root, "images")
    if not os.path.isdir(idir):
        return []
    st = load_state(root)
    out = []
    for f in sorted(os.listdir(idir), key=str.lower):
        if not f.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(f)[0]
        lp = os.path.join(sub(root, "labels"), stem + ".txt")
        n = None
        if os.path.exists(lp):
            with open(lp, encoding="utf-8") as fh:
                n = sum(1 for line in fh if len(line.split()) >= 7)
        out.append(dict(stem=stem, file=f, labels=n, done=bool(st.get(stem, {}).get("done")),
                        pre=os.path.exists(os.path.join(sub(root, "prelabels"), stem + ".txt"))))
    return out


def image_path(root, stem):
    idir = sub(root, "images")
    for ext in IMG_EXT + tuple(e.upper() for e in IMG_EXT):
        p = os.path.join(idir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def add_frames(root, day, img_paths, pred_dir="Predict"):
    """Copy photos of one day into the labelling folder (viewer button "To labelling").
    img_paths: absolute paths of photos inside <root>/<day>. With each photo its prediction
    is copied as the pre-label; hand labels made with the old program (<day>/labels/) become
    the starting labels. Existing files are never overwritten.
    Returns a list of dict(stem, status) with status "copied" / "already there" / "missing"."""
    import predict_aero as pa           # same naming as the predictions (app folder)
    day_dir = os.path.join(root, day)
    res = []
    for img in img_paths:
        if not os.path.isfile(img):
            res.append(dict(stem=os.path.basename(img), status="missing"))
            continue
        ost = pa.out_stem(day_dir, img)
        stem = stem_of(day, ost)
        ext = os.path.splitext(img)[1]
        dst = os.path.join(sub(root, "images"), stem + ext)
        if image_path(root, stem):
            res.append(dict(stem=stem, status="already there"))
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        shutil.copyfile(img, tmp)
        winfs.replace(tmp, dst)
        pred = os.path.join(day_dir, pred_dir, ost + ".txt")
        if os.path.exists(pred):
            pdst = os.path.join(sub(root, "prelabels"), stem + ".txt")
            os.makedirs(os.path.dirname(pdst), exist_ok=True)
            if not os.path.exists(pdst):
                shutil.copyfile(pred, pdst)
        old = os.path.join(day_dir, "labels", ost + ".txt")      # old program's hand labels
        ldst = os.path.join(sub(root, "labels"), stem + ".txt")
        how = ""
        if os.path.exists(old) and not os.path.exists(ldst):
            polys = read_polys(old)
            if polys:
                write_polys(ldst, polys)
                set_info(root, stem, hand=list(range(len(polys))), deleted=[])   # all drawn by hand
                how = " (with %d hand-labelled walruses)" % len(polys)
        res.append(dict(stem=stem, status="copied" + how))
    return res


def stems_in(root):
    """Set of <day>__<group>__<frame> already in the labelling folder (for the viewer)."""
    idir = sub(root, "images")
    if not os.path.isdir(idir):
        return set()
    return {os.path.splitext(f)[0] for f in os.listdir(idir) if f.lower().endswith(IMG_EXT)}


# ----------------------------------------------------------------------------- recycle bin
def recycle(path):
    """Move a file or folder to the Windows Recycle Bin (never deletes for good).
    Returns True on success."""
    if not os.path.exists(path):
        return True
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes as wt

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wt.HWND), ("wFunc", wt.UINT), ("pFrom", wt.LPCWSTR), ("pTo", wt.LPCWSTR),
                    ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wt.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wt.LPCWSTR)]

    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 4, 0x10, 0x40, 0x400
    op = SHFILEOPSTRUCTW(None, FO_DELETE, os.path.abspath(path) + "\0", None,
                         FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI, False, None, None)
    r = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return r == 0 and not op.fAnyOperationsAborted and not os.path.exists(path)

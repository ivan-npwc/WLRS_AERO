# -*- coding: utf-8 -*-
"""
WLRS AERO: tiled walrus segmentation on the graphics card (DirectML) or the CPU, for Windows.

Runs with the program's own Python (<program>\\python, installed by the first start page of
WLRS_AERO.bat) or any Python 3.8+ with numpy, opencv-python-headless and onnxruntime-directml
(GPU or CPU, chosen by itself: see WalrusModel) or onnxruntime (CPU only).

INPUT                                   OUTPUT
  <ROOT>/                                 <ROOT>/
    <day>/                                  <day>/
      <group>/                                Predict/
        S1004851.JPG                            <group>__S1004851.txt
        ...                                     ...

Each .txt is YOLO-seg: one line per walrus, "0 x1 y1 x2 y2 ... xN yN" in 0..1
coordinates of the whole frame (with --save-conf the confidence is the last number).
An empty file means "processed, nothing found".

Big frames (e.g. 8000x6000) are cut into overlapping tiles (--tile, --overlap),
each tile is resized to the model input (640), and duplicates of the same walrus
from neighbouring tiles are merged (IoM = intersection over the smaller mask).
Inside a tile the masks compete pixel by pixel (no mask spills onto its neighbour).
A second pass with 2x bigger tiles (--coarse) adds the walruses the first one missed
(blurred frames, low flights; only confident ones no bigger than 3x the median walrus),
and overlapping masks are finally made disjoint.

Only .jpg/.jpeg/.png/.tif frames are used (DNG, LRV, TS videos are ignored).
Service folders (thumbs, labels, Track, Predict*) are never treated as groups.

Examples:
  python predict_aero.py D:\\WLRS\\CompositionSurveys
  python predict_aero.py D:\\WLRS\\CompositionSurveys --days 20250916T2138AK_UA --limit 5
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
SKIP_DIRS = {"thumbs", "labels", "track", "crops", "check", "labeling"}   # labeling: WLRS_LABEL.bat
HERE = os.path.dirname(os.path.abspath(__file__))           # ...\WLRS_AERO\app
BASE = os.path.dirname(HERE)                                # ...\WLRS_AERO
DEFAULT_MODEL = os.path.join(BASE, "models", "walrus_seg.onnx")


def is_skip(d):
    """Service folders: thumbs, labels, Track, Predict, Predict2, ... and hidden ones."""
    n = d.lower()
    return n in SKIP_DIRS or n.startswith("predict") or d.startswith(".")


# ----------------------------------------------------------------------------- files
def list_days(root, days=None):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p) and not is_skip(d):
            if not days or d in days:
                out.append(p)
    return out


def out_stem(day_dir, img_path):
    """'<group>__<file>' for photos inside a group subfolder, '<file>' for loose ones.
    Same naming as the old R pipeline, so old and new Predict folders are compatible."""
    rel = os.path.relpath(img_path, day_dir).replace("\\", "/").split("/")
    stem = os.path.splitext(rel[-1])[0]
    if len(rel) >= 2:
        prefix = rel[0] + "__"
        if not stem.startswith(prefix):
            return prefix + stem
    return stem


def list_day_images(day_dir):
    imgs = []
    for cur, dirs, files in os.walk(day_dir):
        dirs[:] = sorted(d for d in dirs if not is_skip(d))
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                imgs.append(os.path.join(cur, f))
    return imgs


def read_image(path):
    """cv2.imread cannot open non-ASCII paths on Windows; imdecode can. Applies EXIF rotation."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------- compute device
def gpu_adapters():
    """Hardware graphics adapters of this computer as [(index, name, video memory MB)], index in
    DXGI order (= DirectML device_id). Software ones (Microsoft Basic Render Driver / WARP,
    Basic Display Adapter without a vendor driver) are left out. Windows only, else []."""
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes as wt

    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", wt.UINT), ("DeviceId", wt.UINT),
                    ("SubSysId", wt.UINT), ("Revision", wt.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("LuidLow", wt.DWORD), ("LuidHigh", wt.LONG), ("Flags", wt.UINT)]

    def method(obj, idx, *argtypes):              # COM call through the object's vtable
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[idx])

    out = []
    try:
        iid = GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))
        fac = ctypes.c_void_p()                   # IDXGIFactory1
        if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) < 0:
            return []
        i = 0
        while i < 16:
            ad = ctypes.c_void_p()                # IDXGIFactory1::EnumAdapters1 = vtable 12
            if method(fac, 12, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(fac, i, ctypes.byref(ad)) < 0:
                break                             # DXGI_ERROR_NOT_FOUND: no more adapters
            d = DESC1()                           # IDXGIAdapter1::GetDesc1 = vtable 10
            ok = method(ad, 10, ctypes.POINTER(DESC1))(ad, ctypes.byref(d)) >= 0
            method(ad, 2)(ad)                     # Release
            if ok and not d.Flags & 2 and d.VendorId != 0x1414:   # not software, not Microsoft
                out.append((i, d.Description.strip(), int(d.DedicatedVideoMemory >> 20)))
            i += 1
        method(fac, 2)(fac)
    except Exception:
        pass
    return out


def _same_result(a, b):
    """Do two runs of the model agree? (GPU check against the CPU.) The detection rows may come
    in another order when scores are equal, so the dense protos are compared and the scores sorted."""
    pa_, pb = [o for o in a if o.ndim == 4][0], [o for o in b if o.ndim == 4][0]
    if pa_.shape != pb.shape or not np.isfinite(pa_).all():
        return False
    if np.abs(pa_ - pb).max() > 0.02 * max(1.0, float(np.abs(pb).max())):
        return False
    da, db = [o for o in a if o.ndim == 3][0][0], [o for o in b if o.ndim == 3][0][0]
    if da.shape != db.shape or not np.isfinite(da).all():
        return False
    if da.shape[0] > da.shape[1]:                 # end-to-end (N, 6+32): score in column 4
        sa, sb = np.sort(da[:, 4]), np.sort(db[:, 4])
    else:                                         # standard (4+nc+32, N)
        sa, sb = np.sort(da[4]), np.sort(db[4])
    return float(np.abs(sa - sb).max()) < 0.02


# ----------------------------------------------------------------------------- model
class WalrusModel(object):
    """The ONNX model on the fastest working device of this computer.

    device "auto" (default; or env WLRS_DEVICE): every hardware graphics card (DirectML: NVIDIA,
    AMD, Intel; needs the onnxruntime-directml package) is tried on a test tile. It is used only
    if it gives the same result as the CPU and is clearly faster, else the CPU is used (no GPU,
    a weak integrated GPU, a virtual machine / remote desktop, a broken driver, CPU-only package).
    "gpu": the fastest working GPU even if not faster; "cpu": CPU only; "dml:N": graphics
    adapter N without the check (worker processes get the choice of the main one, see spec()).
    If the GPU fails later (driver reset...), the model goes on on the CPU."""

    def __init__(self, path, threads=0, device=None, log=None):
        import onnxruntime as ort
        self.ort = ort
        self.path = path
        self.threads = int(threads) if threads else (os.cpu_count() or 4)
        self.log = log or (lambda m: None)
        self.cpu = self._session(None)
        self.sess = self.cpu
        inp = self.cpu.get_inputs()[0]
        self.inp = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        meta_path = os.path.splitext(path)[0] + ".json"
        self.meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                self.meta = json.load(f)
        self.device = "CPU (%d threads)" % self.threads
        self.note = ""
        self.gpu_index = None                     # DirectML adapter in use (None: CPU)
        self.gpu_mb = 0                           # its video memory
        mode = (device or os.environ.get("WLRS_DEVICE") or "auto").strip().lower()
        if mode == "cpu":
            self.note = "CPU chosen by the user"
        elif mode.startswith("dml:"):
            self._use_gpu(int(mode[4:]))
        else:
            self._pick_gpu(force=(mode == "gpu"))

    def spec(self):
        """The device for worker processes: "dml:<adapter>" while this model runs on a GPU, else "cpu"."""
        return "cpu" if self.sess is self.cpu or self.gpu_index is None else "dml:%d" % self.gpu_index

    def _use_gpu(self, idx):
        ads = {i: (n, mb) for i, n, mb in gpu_adapters()}
        name, mb = ads.get(idx, ("graphics adapter %d" % idx, 0))
        try:
            self.sess = self._session(idx)
        except Exception as e:
            self.note = "the GPU did not start: %s" % (str(e).strip().splitlines() or ["error"])[-1][:160]
            self.log(self.note + ", using the CPU")
            return
        self.gpu_index, self.gpu_mb = idx, mb
        self.device = "GPU (%s)" % name

    def _session(self, dev):
        ort = self.ort
        so = ort.SessionOptions()
        so.log_severity_level = 3                 # no warnings about nodes placed on the CPU
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if dev is None:
            return ort.InferenceSession(self.path, sess_options=so, providers=["CPUExecutionProvider"])
        so.enable_mem_pattern = False             # both required by DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(self.path, sess_options=so,
                                 providers=[("DmlExecutionProvider", {"device_id": dev}), "CPUExecutionProvider"])
        if s.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML did not start")
        return s

    def _time(self, sess, x, n=5):
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            sess.run(None, {self.inp: x})
            t.append(time.perf_counter() - t0)
        return float(np.median(t))

    def _pick_gpu(self, force=False):
        if "DmlExecutionProvider" not in self.ort.get_available_providers():
            self.note = "no GPU support in the installed components (CPU-only ONNX Runtime)"
            return
        ads = gpu_adapters()
        if not ads:
            self.note = "no graphics card with DirectX 12 found"
            return
        x = np.random.default_rng(0).random((1, 3, self.size, self.size), dtype=np.float32)
        ref = self.cpu.run(None, {self.inp: x})
        t_cpu = self._time(self.cpu, x)
        best, why = None, []
        for idx, name, mb in ads:
            try:
                s = self._session(idx)
                out = s.run(None, {self.inp: x})  # first run also prepares the GPU (slow)
                if not _same_result(out, ref):
                    why.append("%s gives wrong results" % name)
                    continue
                t = self._time(s, x)
            except Exception as e:                # driver too old, no DirectX 12, out of memory...
                why.append("%s: %s" % (name, (str(e).strip().splitlines() or ["error"])[-1][:120]))
                continue
            self.log("   %s: %.0f ms per tile (CPU %.0f ms)" % (name, 1000 * t, 1000 * t_cpu))
            if best is None or t < best[0]:
                best = (t, s, name, idx, mb)
        if best and (force or best[0] < 0.8 * t_cpu):
            self.sess = best[1]
            self.gpu_index, self.gpu_mb = best[3], best[4]
            self.device = "GPU (%s)" % best[2]
            self.note = "%.0f ms per tile, CPU %.0f ms" % (1000 * best[0], 1000 * t_cpu)
        elif best:
            self.note = "%s is not faster than the CPU (%.0f vs %.0f ms per tile)" % (
                best[2], 1000 * best[0], 1000 * t_cpu)
        else:
            self.note = "; ".join(why) or "no usable GPU"

    def run(self, rgb_square):
        x = np.ascontiguousarray(rgb_square.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        try:
            outs = self.sess.run(None, {self.inp: x})
        except Exception as e:
            if self.sess is self.cpu:
                raise
            msg = (str(e).strip().splitlines() or ["error"])[-1][:160]
            self.log("GPU failed (%s), going on with the CPU" % msg)
            self.sess = self.cpu
            self.device = "CPU (%d threads)" % self.threads
            self.note = "the GPU failed: %s" % msg
            outs = self.sess.run(None, {self.inp: x})
        pred = [o for o in outs if o.ndim == 3][0][0]
        protos = [o for o in outs if o.ndim == 4][0][0]
        return pred, protos


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= thr]
    return np.array(keep, dtype=np.int64)


def decode(pred, protos, size, conf, iou, max_det, mask_thr=0.5, compete=True, box_margin=0.0,
           min_keep=0.5):
    """YOLO-seg output -> list of (polygon Nx2 in model-input pixels, score, box[4]).
    Handles the standard (4+nc+32, N) and the end-to-end (N, 6+32) layouts.

    compete=True: pixel-wise competition between the detections of the tile. A pixel
    belongs to a walrus only if its mask logit there is the highest of all boxes that
    cover the pixel. Without it a mask "spills" onto the neighbour and is then cut
    straight by its own box (straight-edged spots in dense herds). A detection that
    keeps less than min_keep of its own mask after the competition is a duplicate
    and is dropped (the competition is then repeated without it).
    box_margin: let the mask extend beyond its box by this fraction of the box size."""
    nm, hp, wp = protos.shape
    boxes, score, coef = _candidates(pred, nm, conf, iou, max_det)
    if len(score) == 0:
        return []
    boxes = np.clip(boxes, 0, size)
    if not compete:
        return _decode_plain(boxes, score, coef, protos, size, mask_thr)
    mask_logit = math.log(mask_thr / (1.0 - mask_thr))
    s = wp / float(size)          # model-input px -> proto px (0.25)
    up = size / float(wp)         # proto px -> model-input px (4)
    n = len(score)
    coef = coef.astype(np.float32)
    bw = (boxes[:, 2] - boxes[:, 0]) * box_margin; bh = (boxes[:, 3] - boxes[:, 1]) * box_margin
    ebox = np.stack([boxes[:, 0] - bw, boxes[:, 1] - bh, boxes[:, 2] + bw, boxes[:, 3] + bh], 1)
    ebox = np.clip(ebox, 0, size)
    NEG = np.float32(-1e4)
    # Everything is done inside each box (proto pixels whose centre is in the box) and in
    # per-tile maps of the best and second best logit: cost ~ sum of box areas, not boxes x tile.
    win, Lw = [], []
    for i in range(n):
        x1, y1, x2, y2 = ebox[i]
        px1 = max(0, int(math.ceil(x1 * s - 0.5))); py1 = max(0, int(math.ceil(y1 * s - 0.5)))
        px2 = min(wp, int(math.floor(x2 * s - 0.5)) + 1); py2 = min(hp, int(math.floor(y2 * s - 0.5)) + 1)
        win.append((px1, py1, px2, py2))
        if px2 > px1 and py2 > py1:
            Lw.append((coef[i] @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1))
        else:
            Lw.append(None)

    def compete_maps(ids):
        top = np.full((hp, wp), NEG, np.float32); second = top.copy(); arg = np.full((hp, wp), -1, np.int32)
        for i in ids:
            if Lw[i] is None:
                continue
            px1, py1, px2, py2 = win[i]
            l = Lw[i]; T = top[py1:py2, px1:px2]; S2 = second[py1:py2, px1:px2]; A = arg[py1:py2, px1:px2]
            gt = l > T
            S2[...] = np.where(gt, T, np.maximum(S2, l))
            T[...] = np.where(gt, l, T)
            A[gt] = i
        return top, second, arg

    alive = list(range(n))
    for _ in range(2):                                   # 2nd pass without the dominated duplicates
        top, second, arg = compete_maps(alive)
        drop = set()
        for i in alive:
            if Lw[i] is None:
                continue
            px1, py1, px2, py2 = win[i]
            own = Lw[i] > mask_logit
            a_own = int(own.sum())
            if a_own and int((own & (arg[py1:py2, px1:px2] == i)).sum()) < min_keep * a_own:
                drop.add(i)
        if not drop:
            break
        alive = [i for i in alive if i not in drop]
    res = []
    for i in alive:
        x1, y1, x2, y2 = ebox[i]
        px1 = max(0, int(math.floor(x1 * s)) - 1); py1 = max(0, int(math.floor(y1 * s)) - 1)
        px2 = min(wp, int(math.ceil(x2 * s)) + 1); py2 = min(hp, int(math.ceil(y2 * s)) + 1)
        if px2 - px1 < 2 or py2 - py1 < 2:
            continue
        li = (coef[i] @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
        a = arg[py1:py2, px1:px2]
        other = np.where(a == i, second[py1:py2, px1:px2], top[py1:py2, px1:px2])
        margin = li - np.maximum(other, NEG / 2)
        size_up = (int(round((px2 - px1) * up)), int(round((py2 - py1) * up)))
        li_up = cv2.resize(li, size_up, interpolation=cv2.INTER_LINEAR)
        mg_up = cv2.resize(margin.astype(np.float32), size_up, interpolation=cv2.INTER_LINEAR)
        m = (li_up > mask_logit) & (mg_up > 0)
        ox, oy = px1 * up, py1 * up
        bx1 = int(max(0, math.floor(x1 - ox))); by1 = int(max(0, math.floor(y1 - oy)))
        bx2 = int(min(m.shape[1], math.ceil(x2 - ox))); by2 = int(min(m.shape[0], math.ceil(y2 - oy)))
        mm = np.zeros(m.shape, np.uint8)
        mm[by1:by2, bx1:bx2] = m[by1:by2, bx1:bx2]
        c = _largest_contour(mm, 0.7)
        if c is None:
            continue
        c[:, 0] += ox; c[:, 1] += oy
        res.append((c, float(score[i]), boxes[i].copy()))
    return res

def _largest_contour(mask_u8, eps):
    cs, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
    return c if len(c) >= 3 else None


def _candidates(pred, nm, conf, iou, max_det):
    if pred.shape[0] < pred.shape[1]:
        p = pred.T
        nc = p.shape[1] - 4 - nm
        score = p[:, 4:4 + nc].max(1)
        sel = score > conf
        p, score = p[sel], score[sel]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        coef = p[:, 4 + nc:]
        if len(score):
            k = nms(boxes, score, iou)[:max_det]
            boxes, score, coef = boxes[k], score[k], coef[k]
    else:
        p = pred[pred[:, 4] > conf]
        boxes, score, coef = p[:, :4], p[:, 4], p[:, 6:]
    return boxes, score, coef


def _decode_plain(boxes, score, coef, protos, size, mask_thr):
    """Standard YOLO: each mask independently, cropped to its box."""
    nm, hp, wp = protos.shape
    mask_logit = math.log(mask_thr / (1.0 - mask_thr))   # sigmoid(x) > thr  <=>  x > logit(thr)
    s = wp / float(size)          # model-input px -> proto px (0.25)
    up = size / float(wp)         # proto px -> model-input px (4)
    res = []
    for i in range(len(score)):
        x1, y1, x2, y2 = boxes[i]
        px1 = max(0, int(math.floor(x1 * s))); py1 = max(0, int(math.floor(y1 * s)))
        px2 = min(wp, int(math.ceil(x2 * s))); py2 = min(hp, int(math.ceil(y2 * s)))
        if px2 - px1 < 1 or py2 - py1 < 1:
            continue
        logit = (coef[i] @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
        m = cv2.resize(logit.astype(np.float32), (int(round((px2 - px1) * up)), int(round((py2 - py1) * up))),
                       interpolation=cv2.INTER_LINEAR) > mask_logit
        ox, oy = px1 * up, py1 * up
        bx1 = int(max(0, math.floor(x1 - ox))); by1 = int(max(0, math.floor(y1 - oy)))
        bx2 = int(min(m.shape[1], math.ceil(x2 - ox))); by2 = int(min(m.shape[0], math.ceil(y2 - oy)))
        mm = np.zeros(m.shape, np.uint8)
        mm[by1:by2, bx1:bx2] = m[by1:by2, bx1:bx2]
        c = _largest_contour(mm, 0.7)
        if c is None:
            continue
        c[:, 0] += ox; c[:, 1] += oy
        res.append((c, float(score[i]), boxes[i].copy()))
    return res


# ----------------------------------------------------------------------------- tiling
def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    n = int(math.ceil((length - tile) / float(stride))) + 1
    # spread tiles evenly so the last one ends exactly at the border
    return [int(round(i * (length - tile) / float(n - 1))) for i in range(n)]


def predict_frame(model, bgr, tile, overlap, conf, iou, max_det, merge_iom, edge_px=3.0, mask_thr=0.5,
                  compete=True, box_margin=0.0, glue=False, deoverlap=True, coarse=2.0, coarse_iom=0.3,
                  coarse_win=0.2):
    """Tiled prediction of one frame -> (list of dets, n_tiles, n_raw).
    Two scales: tiles of `tile` px give the precise masks; tiles `coarse` times bigger find the
    walruses the fine scale misses (blurred frames, low flights: big walruses). A coarse walrus is
    added where no fine one overlaps it (IoM < coarse_iom); it replaces a single fine one when it
    is much more confident (by coarse_win), e.g. a whole walrus instead of a piece.
    glue=True: a walrus cut by tile borders is put together from its pieces (union of the
    fragments from neighbouring tiles, like SAHI's GREEDYNMM). glue=False: a piece outside its
    tile's core is dropped, of the copies the whole and bigger one wins.
    deoverlap=True: where two final masks still overlap, the area goes to the more confident one."""
    kw = dict(edge_px=edge_px, mask_thr=mask_thr, compete=compete, box_margin=box_margin)
    one = _pass_glue if glue else _predict_frame_v1
    dets, n_tiles, n_raw = one(model, bgr, tile, overlap, conf, iou, max_det, merge_iom, **kw)
    H, W = bgr.shape[:2]
    if coarse and coarse > 1 and tile < max(W, H):
        ct = int(round(tile * coarse))
        cd, nt, nr = one(model, bgr, ct, int(round(overlap * coarse)), conf, iou, max_det, merge_iom, **kw)
        dets = add_coarse(dets, cd, coarse_iom, coarse_win)
        n_tiles += nt; n_raw += nr
    if deoverlap:
        dets = resolve_overlaps(dets)
    return dets, n_tiles, n_raw


def _area(d):
    return abs(cv2.contourArea(d["poly"].astype(np.float32)))


def add_coarse(fine, coarse, iom_thr=0.3, win=0.2, cell=512, max_area=3.0, min_conf=0.5):
    """Merge the coarse-scale walruses into the fine-scale ones (see predict_frame).
    Only confident coarse walruses (>= min_conf) of a sane size are used: at most max_area times
    the median area of the confident fine walruses of the frame. On days where the walruses look
    small the coarse tiles also take patches of sand or surf for big walruses."""
    ref = [_area(f) for f in fine if f["score"] >= 0.5]
    if len(ref) < 5:
        ref = [_area(f) for f in fine]
    cap = max_area * float(np.median(ref)) if len(ref) >= 5 else float("inf")
    coarse = [c for c in coarse if c["score"] >= min_conf and _area(c) <= cap]
    for d in fine + coarse:
        d["box"] = np.array([d["poly"][:, 0].min(), d["poly"][:, 1].min(), d["poly"][:, 0].max(), d["poly"][:, 1].max()])
    grid = {}
    for k, f in enumerate(fine):
        for c in _cells(f["box"], cell):
            grid.setdefault(c, []).append(k)
    alive = [True] * len(fine)
    added = []
    for c in coarse:
        hit = [k for k in {k for q in _cells(c["box"], cell) for k in grid.get(q, ())}
               if alive[k] and _overlap_boxes(c["box"], fine[k]["box"]) and _iom(c["poly"], fine[k]["poly"]) > iom_thr]
        if not hit:
            added.append(c)
        elif len(hit) == 1 and c["score"] > fine[hit[0]]["score"] + win:
            alive[hit[0]] = False
            added.append(c)
    return [f for f, a in zip(fine, alive) if a] + added


def _pass_glue(model, bgr, tile, overlap, conf, iou, max_det, merge_iom, edge_px=3.0, mask_thr=0.5,
               compete=True, box_margin=0.0):
    """One scale with gluing of cut walruses (see predict_frame)."""
    H, W = bgr.shape[:2]
    size = model.size
    tw, th = min(tile, W), min(tile, H)
    dets = []
    n_tiles = 0
    half = overlap / 2.0
    for y0 in tile_starts(H, th, overlap):
        for x0 in tile_starts(W, tw, overlap):
            crop = bgr[y0:y0 + th, x0:x0 + tw]
            scale = size / float(max(tw, th))
            rs = cv2.resize(crop, (int(round(tw * scale)), int(round(th * scale))), interpolation=cv2.INTER_AREA)
            sq = np.full((size, size, 3), 114, np.uint8)
            sq[:rs.shape[0], :rs.shape[1]] = rs
            pred, protos = model.run(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))
            n_tiles += 1
            inner = (x0 > 0, y0 > 0, x0 + tw < W, y0 + th < H)
            lim = (rs.shape[1], rs.shape[0])
            core = (x0 + (half if inner[0] else 0), y0 + (half if inner[1] else 0),
                    x0 + tw - (half if inner[2] else 0), y0 + th - (half if inner[3] else 0))
            for poly, sc, b in decode(pred, protos, size, conf, iou, max_det, mask_thr, compete, box_margin):
                cut = ((inner[0] and b[0] <= edge_px) or (inner[1] and b[1] <= edge_px) or
                       (inner[2] and b[2] >= lim[0] - edge_px) or (inner[3] and b[3] >= lim[1] - edge_px))
                fp = poly / scale
                fp[:, 0] += x0; fp[:, 1] += y0
                box = np.array([fp[:, 0].min(), fp[:, 1].min(), fp[:, 0].max(), fp[:, 1].max()])
                # distance (frame px) from the walrus to the nearest tile border inside the frame
                dist = [box[0] - x0 if inner[0] else 1e9, box[1] - y0 if inner[1] else 1e9,
                        x0 + tw - box[2] if inner[2] else 1e9, y0 + th - box[3] if inner[3] else 1e9]
                mx, my = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                dets.append({"poly": fp, "score": sc, "cut": bool(cut), "box": box, "centr": min(dist),
                             "core_ok": core[0] <= mx < core[2] and core[1] <= my < core[3], "glued": False})
    n_raw = len(dets)
    return glue_merge(dets, merge_iom), n_tiles, n_raw


def _poly_mask(polys, lo, w, h):
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p - lo).astype(np.int32)], 1)
    return m


def _bbox_of(polys):
    lo = np.floor(np.min([p.min(0) for p in polys], 0)) - 2
    hi = np.ceil(np.max([p.max(0) for p in polys], 0)) + 2
    return lo, int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1


def _iom(a, b, f=0.25):
    """intersection / smaller area of two frame polygons (rasterised at scale f)."""
    lo, w, h = _bbox_of([a, b])
    w = max(1, int(math.ceil(w * f)) + 1); h = max(1, int(math.ceil(h * f)) + 1)
    ma = np.zeros((h, w), np.uint8); mb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.round((a - lo) * f).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((b - lo) * f).astype(np.int32)], 1)
    inter = float(np.logical_and(ma, mb).sum())
    return inter / (float(min(ma.sum(), mb.sum())) or 1.0)


def _union(a, b):
    lo, w, h = _bbox_of([a, b])
    m = _poly_mask([a, b], lo, w, h)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))   # bridge the seam
    c = _largest_contour(m, 1.5)
    return a if c is None else c + lo


def _cells(box, cell):
    return [(cx, cy) for cx in range(int(box[0] // cell), int(box[2] // cell) + 1)
            for cy in range(int(box[1] // cell), int(box[3] // cell) + 1)]


def _overlap_boxes(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def glue_merge(dets, iom_thr, cell=512):
    order = sorted(range(len(dets)), key=lambda i: (dets[i]["cut"], -dets[i]["centr"], -dets[i]["score"]))
    grid, kept = {}, []
    for i in order:
        d = dets[i]
        best, bk = iom_thr, None
        for k in {k for c in _cells(d["box"], cell) for k in grid.get(c, ())}:
            e = dets[k]
            if not _overlap_boxes(d["box"], e["box"]):
                continue
            r = _iom(d["poly"], e["poly"])
            if r > best:
                best, bk = r, k
        if bk is None:
            kept.append(i)
            for c in _cells(d["box"], cell):
                grid.setdefault(c, []).append(i)
        elif d["cut"] and dets[bk]["cut"]:
            # two pieces of one walrus from neighbouring tiles -> put it together
            e = dets[bk]
            e["poly"] = _union(e["poly"], d["poly"])
            e["box"] = np.array([e["poly"][:, 0].min(), e["poly"][:, 1].min(),
                                 e["poly"][:, 0].max(), e["poly"][:, 1].max()])
            e["score"] = max(e["score"], d["score"]); e["glued"] = True
            for c in _cells(e["box"], cell):
                if bk not in grid.setdefault(c, []):
                    grid[c].append(bk)
        # else: duplicate of a better (whole / more central) copy -> drop
    # a lone piece outside its tile's core: the neighbouring tile is responsible for it
    kept = [i for i in kept if not (dets[i]["cut"] and not dets[i]["glued"] and not dets[i]["core_ok"])]
    # a glued walrus grew after it was checked: drop it if it repeats a whole copy
    whole = [i for i in kept if not dets[i]["cut"]]
    wgrid = {}
    for i in whole:
        for c in _cells(dets[i]["box"], cell):
            wgrid.setdefault(c, []).append(i)
    out = []
    for i in kept:
        d = dets[i]
        if d["glued"] and any(_overlap_boxes(d["box"], dets[k]["box"]) and _iom(d["poly"], dets[k]["poly"]) > iom_thr
                              for k in {k for c in _cells(d["box"], cell) for k in wgrid.get(c, ())}):
            continue
        out.append(d)
    return out


def resolve_overlaps(dets, cell=512, min_left=0.35):
    """Where two masks overlap, the overlapping area goes to the more confident one.
    A mask that loses most of its area this way is a duplicate and is dropped."""
    for d in dets:
        d["box"] = np.array([d["poly"][:, 0].min(), d["poly"][:, 1].min(), d["poly"][:, 0].max(), d["poly"][:, 1].max()])
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["score"])
    grid, alive = {}, [True] * len(dets)
    for i in order:                      # i loses to every more confident neighbour already placed
        d = dets[i]
        nb = [k for k in {k for c in _cells(d["box"], cell) for k in grid.get(c, ())}
              if _overlap_boxes(d["box"], dets[k]["box"])]
        if nb:
            lo, w, h = _bbox_of([d["poly"]] + [dets[k]["poly"] for k in nb])
            mine = _poly_mask([d["poly"]], lo, w, h)
            a0 = int(mine.sum())
            others = _poly_mask([dets[k]["poly"] for k in nb], lo, w, h)
            if a0 and np.logical_and(mine, others).any():
                left = mine & (1 - others)
                if left.sum() < min_left * a0:
                    alive[i] = False
                    continue
                c = _largest_contour(left.astype(np.uint8), 1.5)
                if c is None:
                    alive[i] = False
                    continue
                d["poly"] = c + lo
                d["box"] = np.array([d["poly"][:, 0].min(), d["poly"][:, 1].min(),
                                     d["poly"][:, 0].max(), d["poly"][:, 1].max()])
        for c in _cells(d["box"], cell):
            grid.setdefault(c, []).append(i)
    return [d for d, a in zip(dets, alive) if a]


def _predict_frame_v1(model, bgr, tile, overlap, conf, iou, max_det, merge_iom, edge_px=3.0, mask_thr=0.5,
                      compete=True, box_margin=0.0):
    """One scale: pieces outside the tile core dropped, the whole and bigger copy wins."""
    H, W = bgr.shape[:2]
    size = model.size
    tw, th = min(tile, W), min(tile, H)
    dets = []  # dicts: poly (frame px), score, box, cut
    n_tiles = 0
    for y0 in tile_starts(H, th, overlap):
        for x0 in tile_starts(W, tw, overlap):
            crop = bgr[y0:y0 + th, x0:x0 + tw]
            side = max(tw, th)
            scale = size / float(side)
            rs = cv2.resize(crop, (int(round(tw * scale)), int(round(th * scale))), interpolation=cv2.INTER_AREA)
            sq = np.full((size, size, 3), 114, np.uint8)
            sq[:rs.shape[0], :rs.shape[1]] = rs
            pred, protos = model.run(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))
            n_tiles += 1
            # which tile borders are inside the frame (an object touching them may be cut)
            inner = (x0 > 0, y0 > 0, x0 + tw < W, y0 + th < H)
            lim = (rs.shape[1], rs.shape[0])
            # "core" of the tile: the part this tile is responsible for (half of the
            # overlap is given to each neighbour). A walrus cut by the tile border is
            # kept only if its centre is in the core; otherwise the neighbouring tile
            # sees it whole and this fragment is dropped.
            half = overlap / 2.0
            cx1 = x0 + (half if inner[0] else 0); cy1 = y0 + (half if inner[1] else 0)
            cx2 = x0 + tw - (half if inner[2] else 0); cy2 = y0 + th - (half if inner[3] else 0)
            for poly, sc, b in decode(pred, protos, size, conf, iou, max_det, mask_thr, compete, box_margin):
                cut = ((inner[0] and b[0] <= edge_px) or (inner[1] and b[1] <= edge_px) or
                       (inner[2] and b[2] >= lim[0] - edge_px) or (inner[3] and b[3] >= lim[1] - edge_px))
                fp = poly / scale
                fp[:, 0] += x0; fp[:, 1] += y0
                box = np.array([fp[:, 0].min(), fp[:, 1].min(), fp[:, 0].max(), fp[:, 1].max()])
                if cut:
                    mx, my = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    if not (cx1 <= mx < cx2 and cy1 <= my < cy2):
                        continue
                dets.append({"poly": fp, "score": sc, "cut": bool(cut), "box": box})
    return merge(dets, merge_iom), n_tiles, len(dets)


def _mask_in(poly, ox, oy, w, h, f):
    m = np.zeros((h, w), np.uint8)
    pts = np.round((poly - [ox, oy]) * f).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def merge(dets, iom_thr, cell=512, f=0.25):
    """Drop duplicates of one walrus seen in several tiles. Whole (uncut) and larger
    masks win; a candidate is a duplicate if it overlaps a kept mask by more than
    iom_thr of the smaller one."""
    for d in dets:
        d["area"] = abs(cv2.contourArea(d["poly"].astype(np.float32)))
    order = sorted(range(len(dets)), key=lambda i: (dets[i]["cut"], -dets[i]["area"], -dets[i]["score"]))
    grid = {}
    kept = []
    for i in order:
        d = dets[i]
        x1, y1, x2, y2 = d["box"]
        cells = [(cx, cy) for cx in range(int(x1 // cell), int(x2 // cell) + 1)
                 for cy in range(int(y1 // cell), int(y2 // cell) + 1)]
        cand = {k for c in cells for k in grid.get(c, ())}
        dup = False
        for k in cand:
            e = dets[k]
            ix1, iy1 = max(x1, e["box"][0]), max(y1, e["box"][1])
            ix2, iy2 = min(x2, e["box"][2]), min(y2, e["box"][3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            ux1, uy1 = min(x1, e["box"][0]), min(y1, e["box"][1])
            ux2, uy2 = max(x2, e["box"][2]), max(y2, e["box"][3])
            w = max(1, int(math.ceil((ux2 - ux1) * f)) + 1); h = max(1, int(math.ceil((uy2 - uy1) * f)) + 1)
            a = _mask_in(d["poly"], ux1, uy1, w, h, f); b = _mask_in(e["poly"], ux1, uy1, w, h, f)
            inter = float(np.logical_and(a, b).sum())
            small = float(min(a.sum(), b.sum())) or 1.0
            if inter / small > iom_thr:
                dup = True
                break
        if not dup:
            kept.append(i)
            for c in cells:
                grid.setdefault(c, []).append(i)
    return [dets[i] for i in kept]


def write_txt(path, dets, W, H, save_conf):
    lines = []
    for d in dets:
        p = d["poly"]
        xs = np.clip(p[:, 0] / W, 0, 1); ys = np.clip(p[:, 1] / H, 0, 1)
        row = "0 " + " ".join("%.6f %.6f" % (x, y) for x, y in zip(xs, ys))
        if save_conf:
            row += " %.4f" % d["score"]
        lines.append(row)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, path)  # a .txt exists only for fully processed frames


# ----------------------------------------------------------------------------- one frame
DEFAULTS = dict(conf=0.35, iou=0.7, merge_iom=0.6, mask_thr=0.7, max_det=1000, save_conf=True,
                compete=True, box_margin=0.1, glue=False, deoverlap=True, coarse=2.0)


def tile_params(model, tile=None, overlap=None):
    t = tile or int(model.meta.get("tile_px", 1536))
    o = overlap if overlap is not None else int(model.meta.get("tile_overlap_px", 512))
    if o >= t:
        raise ValueError("overlap must be smaller than tile")
    return t, o


def predict_file(model, img_path, out_path, tile, overlap, conf=0.35, iou=0.7, merge_iom=0.6,
                 mask_thr=0.7, max_det=1000, save_conf=True, **opts):
    """Predict one frame and write its .txt. Returns dict(n, W, H, tiles, raw) or None if unreadable.
    Used by the command line below and by wlrs_server.py (the viewer's Predict buttons).
    opts: compete, box_margin, glue, deoverlap (see predict_frame)."""
    bgr = read_image(img_path)
    if bgr is None:
        return None
    H, W = bgr.shape[:2]
    dets, n_tiles, n_raw = predict_frame(model, bgr, tile, overlap, conf, iou, max_det, merge_iom,
                                         mask_thr=mask_thr, **opts)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_txt(out_path, dets, W, H, save_conf)
    return dict(n=len(dets), W=W, H=H, tiles=n_tiles, raw=n_raw)


# ----------------------------------------------------------------------------- several frames at once
# The network is fast (on a GPU ~0.4 s per frame), but the masks of a frame are made on one
# processor core (~2-3 s). So several frames are predicted at once in worker processes.
# Measured on a 24-core laptop, RTX 5080: GPU 2.6 s/frame alone, 0.85 with 4 frames at once;
# CPU only 5.1 s/frame alone, 2.8 with 6 at once. Peak memory per worker: ~1 GB (GPU), ~0.65 GB (CPU).
WORKER_MB_GPU, WORKER_MB_CPU, RESERVE_MB = 1100, 750, 2000
WORKER_VRAM_MB, RESERVE_VRAM_MB = 400, 800     # graphics memory: ~350 MB per worker measured


def free_ram_mb():
    """Free physical memory in MB (Windows), None if unknown."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMSTAT(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + \
                   [(n, ctypes.c_uint64) for n in ("TotalPhys", "AvailPhys", "TotalPageFile", "AvailPageFile",
                                                   "TotalVirtual", "AvailVirtual", "AvailExtendedVirtual")]
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return int(m.AvailPhys >> 20)


def auto_workers(model, n_frames=10 ** 9):
    """How many frames to predict at once: env WLRS_WORKERS, else one per 4 processor threads
    (at most 6), as many as the free memory and the graphics memory allow, never more than
    the frames."""
    try:
        n = int(os.environ.get("WLRS_WORKERS") or 0)
    except ValueError:
        n = 0
    if n <= 0:
        gpu = model.spec() != "cpu"
        n = max(1, min(6, (os.cpu_count() or 4) // 4))
        free = free_ram_mb()
        if free is not None:
            n = min(n, max(1, (free - RESERVE_MB) // (WORKER_MB_GPU if gpu else WORKER_MB_CPU)))
        if gpu and model.gpu_mb:
            if model.gpu_mb >= 1024:
                n = min(n, max(1, (model.gpu_mb - RESERVE_VRAM_MB) // WORKER_VRAM_MB))
            else:                                 # built-in graphics: shares the main memory
                n = min(n, 2)
    return int(max(1, min(n, n_frames)))


_WORKER = {}


def _exit_with_parent():
    """A worker ends as soon as the program that started it ends (killed, crashed, window closed):
    no worker is left behind holding memory."""
    if os.name != "nt":
        return
    import ctypes
    import threading
    k32 = ctypes.WinDLL("kernel32")
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    h = k32.OpenProcess(0x00100000, 0, os.getppid())   # SYNCHRONIZE
    if not h:
        os._exit(1)                               # the parent is already gone

    def watch():
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _worker_init(model_path, device, threads):
    _exit_with_parent()
    cv2.setNumThreads(threads)
    _WORKER["model"] = WalrusModel(model_path, threads, device)


def _worker_frame(img_path, out_path, tile, overlap, opts):
    m = _WORKER["model"]
    t = time.time()
    r = predict_file(m, img_path, out_path, tile, overlap, **opts)
    return r, time.time() - t, m.spec(), m.note


def _pool_run(model, jobs, tile, overlap, opts, n, stop, log):
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    threads = max(1, (os.cpu_count() or 4) // n)
    # numpy's OpenBLAS reads this when a worker starts: each worker uses its share of the cores
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    spec = model.spec()
    ex = ProcessPoolExecutor(n, initializer=_worker_init, initargs=(model.path, spec, threads))
    pending = {}
    todo = iter(jobs)
    warned = False

    def fill():        # one frame per worker in flight: Stop waits only for the frames being done
        while len(pending) < n and not stop():
            j = next(todo, None)
            if j is None:
                return
            pending[ex.submit(_worker_frame, j[1], j[2], tile, overlap, opts)] = j

    try:
        fill()
        while pending:
            fin, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                j = pending.pop(f)
                r, sec, wspec, wnote = f.result()
                if wspec != spec and not warned:  # this worker's GPU failed: it went on on the CPU
                    warned = True
                    log("a worker process went on with the CPU: %s" % wnote)
                    model.note = (model.note + "; " if model.note else "") + "a worker went on with the CPU: " + wnote
                yield j[0], r, sec
            fill()
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def predict_many(model, jobs, tile, overlap, opts, workers=0, stop=None, log=print):
    """Predict frames, several at once. jobs: [(key, img_path, out_path)], key unique.
    Yields (key, result, seconds) as frames get ready (with several workers not in order);
    result is predict_file's dict, None for an unreadable image; seconds = time of that frame.
    workers: frames at once (0: auto_workers). One frame or one worker: in this process.
    Worker processes use the device this model chose (no new GPU check).
    stop(): checked before a new frame starts; frames already started are finished.
    If a worker process dies (out of memory, a crash), the frames left are done with half as
    many workers, at last one by one in this process."""
    from concurrent.futures.process import BrokenProcessPool
    jobs = list(jobs)
    stop = stop or (lambda: False)
    n = min(workers or auto_workers(model, len(jobs)), len(jobs))
    done = set()
    while n > 1:
        left = [j for j in jobs if j[0] not in done]
        try:
            for key, r, sec in _pool_run(model, left, tile, overlap, opts, min(n, len(left)), stop, log):
                done.add(key)
                yield key, r, sec
            return
        except BrokenProcessPool as e:
            n //= 2
            log("a worker process died (%s); going on with %d frame%s at once"
                % (str(e) or "crash", max(n, 1), "s" if n > 1 else ""))
    for key, img, out in jobs:
        if key in done:
            continue
        if stop():
            return
        t = time.time()
        r = predict_file(model, img, out, tile, overlap, **opts)
        yield key, r, time.time() - t


# ----------------------------------------------------------------------------- main
def fmt_time(sec):
    sec = int(sec)
    return "%d:%02d:%02d" % (sec // 3600, sec % 3600 // 60, sec % 60)


def main():
    ap = argparse.ArgumentParser(description="WLRS AERO: walrus segmentation (tiled), on the graphics card or the CPU.")
    ap.add_argument("root", help="folder with day folders (e.g. D:\\WLRS\\CompositionSurveys)")
    ap.add_argument("--days", nargs="*", help="only these day folders (default: all)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--conf", type=float, default=0.35, help="confidence threshold (default 0.35)")
    ap.add_argument("--iou", type=float, default=0.7, help="box NMS inside a tile (default 0.7)")
    ap.add_argument("--tile", type=int, default=None, help="tile side in frame pixels (default from model .json, 1536)")
    ap.add_argument("--overlap", type=int, default=None, help="tile overlap in pixels (default from model .json, 512)")
    ap.add_argument("--merge-iom", type=float, default=0.6, help="duplicate threshold between tiles (default 0.6)")
    ap.add_argument("--mask-thr", type=float, default=0.7,
                    help="mask probability threshold (default 0.7: fewer masks spilling onto neighbours "
                         "and cut straight by the box in dense herds; 0.5 = Ultralytics default)")
    ap.add_argument("--max-det", type=int, default=1000, help="max walruses per tile")
    ap.add_argument("--coarse", type=float, default=DEFAULTS["coarse"],
                    help="second pass with tiles this many times bigger, finds walruses the first pass "
                         "misses on blurred frames / low flights (default 2; 0 = one pass only)")
    ap.add_argument("--out", default="Predict", help="output subfolder inside each day (default Predict)")
    ap.add_argument("--no-conf", dest="save_conf", action="store_false",
                    help="do not append the confidence to every line (by default it is appended)")
    ap.add_argument("--save-conf", dest="save_conf", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--redo", action="store_true", help="predict again even if the .txt exists")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames per day (for a test)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default all)")
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default=None,
                    help="auto (default): the graphics card if it is faster than the CPU and gives the "
                         "same result; gpu: the graphics card; cpu: the processor only")
    ap.add_argument("--workers", type=int, default=0,
                    help="frames predicted at once in separate processes (default: auto, one per 4 "
                         "processor threads, at most 6, as the free memory allows; env WLRS_WORKERS)")
    a = ap.parse_args()

    if not os.path.isdir(a.root):
        sys.exit("Root folder not found: %s" % a.root)
    if not os.path.exists(a.model):
        sys.exit("Model not found: %s" % a.model)

    print(" checking the graphics card ...")
    model = WalrusModel(a.model, a.threads, a.device, log=print)
    try:
        tile, overlap = tile_params(model, a.tile, a.overlap)
    except ValueError:
        sys.exit("--overlap must be smaller than --tile")

    print("=" * 70)
    print(" WLRS AERO predict")
    print(" model   : %s  (input %d%s)" % (os.path.basename(a.model), model.size,
                                         ", DRAFT weights" if model.meta.get("draft") else ""))
    print(" device  : %s%s" % (model.device, "  (%s)" % model.note if model.note else ""))
    print(" root    : %s" % a.root)
    print(" tiles   : %d px, overlap %d px%s | conf %.2f | merge IoM %.2f"
          % (tile, overlap, " + %d px" % round(tile * a.coarse) if a.coarse > 1 else "", a.conf, a.merge_iom))
    print("=" * 70)

    days = list_days(a.root, a.days)
    if not days:
        sys.exit("No day folders found in %s" % a.root)

    jobs = []
    for day in days:
        imgs = list_day_images(day)
        if a.limit:
            imgs = imgs[:a.limit]
        out_dir = os.path.join(day, a.out)
        n_done = 0
        for p in imgs:
            o = os.path.join(out_dir, out_stem(day, p) + ".txt")
            if not a.redo and os.path.exists(o):
                n_done += 1
                continue
            jobs.append((day, p, o))
        print(" %-28s frames %6d   already done %6d" % (os.path.basename(day), len(imgs), n_done))
    print(" to process: %d frames\n" % len(jobs))

    opts = dict(conf=a.conf, iou=a.iou, merge_iom=a.merge_iom, mask_thr=a.mask_thr, max_det=a.max_det,
                save_conf=a.save_conf, compete=DEFAULTS["compete"], box_margin=DEFAULTS["box_margin"],
                glue=DEFAULTS["glue"], deoverlap=DEFAULTS["deoverlap"], coarse=a.coarse)
    n_w = min(a.workers or auto_workers(model, len(jobs)), max(1, len(jobs)))
    print(" frames at once: %d%s\n" % (n_w, "" if n_w > 1 else " (one process)"))
    t0 = time.time()
    total_w = 0
    day_of = {o: (day, p) for day, p, o in jobs}
    for k, (o, r, sec) in enumerate(predict_many(model, [(o, p, o) for day, p, o in jobs], tile, overlap, opts,
                                                 n_w, log=lambda m: print(" " + m)), 1):
        day, p = day_of[o]
        if r is None:
            print(" [%d/%d] cannot read %s" % (k, len(jobs), p))
            continue
        total_w += r["n"]
        el = time.time() - t0
        eta = el / k * (len(jobs) - k)
        print(" [%d/%d] %s/%s  %dx%d  %d tiles  walruses %d (raw %d)  %.1fs  | ETA %s"
              % (k, len(jobs), os.path.basename(day), os.path.basename(o)[:-4], r["W"], r["H"], r["tiles"],
                 r["n"], r["raw"], sec, fmt_time(eta)))
        sys.stdout.flush()

    print("\nDone: %d frames, %d walruses, %s" % (len(jobs), total_w, fmt_time(time.time() - t0)))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
WLRS AERO: local server for viewer.html with "Predict" buttons and walrus tracks.

Started by WLRS_AERO.bat (through launcher.ps1) with the program's own Python, listens on
127.0.0.1 only (this computer), serves the viewer and the survey folder to the browser,
runs predictions for a frame / selected frames / a group / a day / all days in the
background, and builds the walrus tracks of each group (track_aero.py).

  python wlrs_server.py [ROOT] [--port 8770] [--no-browser]
  ROOT default: the data folder chosen last time in the viewer (app\\settings.json), else
  D:\\WLRS\\CompositionSurveys
"""
import argparse
import json
import mimetypes
import os
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))                   # ...\WLRS_AERO\app
LABELING = os.path.join(os.path.dirname(HERE), "labeling")          # label_data.py ("To labelling")
sys.path.insert(0, HERE)        # the embedded Python does not add the script's folder by itself
sys.path.insert(1, LABELING)
import predict_aero as pa  # noqa: E402
import track_aero as ta  # noqa: E402
import group_aero as ga  # noqa: E402
import folder_dialog as fd  # noqa: E402
import winfs  # noqa: E402

ROOT = None
MODEL_PATH = pa.DEFAULT_MODEL          # ...\WLRS_AERO\models\walrus_seg.onnx
OUT_DIR = "Predict"
TRACK_DIR = "Track"
VIEW_CONF = 0.5                        # default of the viewer's confidence slider
SMALL_JOB = 3                          # Predict of this many photos or fewer: no new groups, no tracks


# ----------------------------------------------------------------------------- paths
def safe_name(n):
    """One path component, no tricks."""
    return bool(n) and n not in (".", "..") and not any(c in n for c in '/\\:*?"<>|')


def resolve(rel):
    """Relative 'a/b/c' -> absolute path inside ROOT, or None."""
    parts = [p for p in (rel or "").split("/") if p]
    if not all(safe_name(p) for p in parts):
        return None
    full = os.path.realpath(os.path.join(ROOT, *parts))
    root = os.path.realpath(ROOT)
    # a drive root (E:\) already ends with the separator
    if full != root and not full.startswith(root if root.endswith(os.sep) else root + os.sep):
        return None
    return full


def set_root(path):
    """Switch to another data folder (the viewer's Day list: Choose data folder…) and remember it."""
    global ROOT
    ROOT = os.path.abspath(path)
    fd.save_root(ROOT)
    print(" folder: %s" % ROOT)


def root_info():
    return dict(root=ROOT, rootName=os.path.basename(os.path.normpath(ROOT)) or ROOT, rootOk=os.path.isdir(ROOT))


# ----------------------------------------------------------------------------- photo icons
THUMB_W, THUMB_Q = 300, 80             # as the old R app (global.r, generate_thumbnail): 300 px wide, JPEG 80


def thumb_paths(img):
    """Icon of a photo: <day>/thumbs/<photo path inside the day> (the layout of the old app), or
    <day>/thumbs/<name> (some days have them there)."""
    rel = os.path.relpath(img, ROOT).split(os.sep)          # day, [folders...], name
    day, rest = (os.path.join(ROOT, rel[0]), rel[1:]) if len(rel) > 1 else (ROOT, rel)
    return os.path.join(day, "thumbs", *rest), os.path.join(day, "thumbs", rel[-1])


def make_thumb(img, dst):
    """Make the icon of a photo, save it to dst (for the next time) and return its JPEG bytes."""
    import cv2
    import numpy as np
    data = np.fromfile(img, np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_8)    # JPEG decoded at 1/8 size: ~10x faster
    if bgr is None:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if w > THUMB_W:
        bgr = cv2.resize(bgr, (THUMB_W, max(1, int(round(h * THUMB_W / float(w))))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, THUMB_Q])
    if not ok:
        return None
    b = buf.tobytes()
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = "%s.%d.part" % (dst, threading.get_ident())
        with open(tmp, "wb") as f:
            f.write(b)
        winfs.replace(tmp, dst)               # never a half-written icon
    except OSError:
        pass                                  # read-only folder: only shown, not saved
    return b


def group_of(day_dir, img):
    rel = os.path.relpath(img, day_dir).replace("\\", "/").split("/")
    return rel[0] if len(rel) >= 2 else ""


def day_group_names(day_dir):
    """Groups of a day: the found groups (Groups.json) or else the folders (a job that builds
    tracks groups such a day first, see Job._track)."""
    if ga.load_groups(day_dir) is not None:
        return sorted(g for g in ga.day_groups(day_dir) if g)
    return sorted({group_of(day_dir, p) for p in pa.list_day_images(day_dir)})


def track_paths(day_dir, g):
    """Photos of a group for its walrus tracks: the series without the overview photos of another
    zoom. Walruses are tracked only within a found group (photo series from one point): [] for the
    photos in no group and for a day not grouped yet (Groups.json)."""
    if not g or ga.load_groups(day_dir) is None:
        return []
    return ga.day_groups(day_dir, series_only=True).get(g, [])


def has_pred(day_dir, paths):
    return any(os.path.exists(os.path.join(day_dir, OUT_DIR, pa.out_stem(day_dir, p) + ".txt")) for p in paths)


def tracks_stale(day_dir, group, paths):
    """True if the group has predictions and its Track json is missing or older than them."""
    newest = 0.0
    for p in paths:
        try:
            newest = max(newest, os.path.getmtime(os.path.join(day_dir, OUT_DIR, pa.out_stem(day_dir, p) + ".txt")))
        except OSError:
            pass
    if not newest:
        return False
    try:
        return os.path.getmtime(os.path.join(day_dir, TRACK_DIR, (group or "_") + ".json")) < newest
    except OSError:
        return True


# ----------------------------------------------------------------------------- background job
class Job(object):
    """One job at a time: predict frames (skipping finished ones unless redo), then (re)build
    the tracks of the groups it touched."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.model = None
        self.device = ""                 # filled once the model is loaded
        self.device_note = ""
        self.workers = 0                 # frames predicted at once by the running job
        self.id = 0
        self.state = dict(running=False, id=0, label="", total=0, done=0, skipped=0, walruses=0,
                          current="", started=0.0, eta=None, error="", stopped=False, finished=[])
        self.stop_flag = False

    def status(self, since):
        with self.lock:
            s = dict(self.state)
            s["finished"] = self.state["finished"][since:]
            s["nfinished"] = len(self.state["finished"])
        if s.get("started"):
            s["elapsed"] = (s.get("ended") or time.time()) - s["started"]
        m = self.model                   # "CPU (n threads)"
        s["device"] = m.device if m else self.device
        s["deviceNote"] = m.note if m else self.device_note
        if s["running"] and self.workers > 1:
            s["device"] += " · %d frames at once" % self.workers
        return s

    def load_model(self):
        """Load the model once (on the CPU)."""
        with self.model_lock:
            if self.model is None:
                self.device = "loading the model..."
                try:
                    self.model = pa.WalrusModel(MODEL_PATH, log=print)
                except Exception as e:
                    self.device, self.device_note = "error", "%s: %s" % (type(e).__name__, e)
                    raise
                print(" compute: %s%s" % (self.model.device, "  (%s)" % self.model.note if self.model.note else ""))
            return self.model

    def start(self, label, items, redo, groups, force_track=False, regroup=None, small=False):
        """items: [(day_name, img_path, out_path)]; groups: [(day_name, day_dir, group)] to track;
        regroup: [(day_name, day_dir)] split into groups again after the predictions, then the walrus
        tracks of the groups with predicted photos are built; small: a prediction of a few photos only
        (no groups, no tracks: the viewer says so)."""
        regroup = regroup or []
        steps = []                                # what the job will do, shown in the viewer and the console
        if items:
            steps.append("Predict %d photo%s" % (len(items), "" if len(items) == 1 else "s"))
        steps += ["Find groups (photo series from one point): day %s" % d for d, _ in regroup]
        if regroup or groups:
            steps.append("Build walrus tracks")
        with self.lock:
            if self.state["running"]:
                return False
            self.id += 1
            self.stop_flag = False
            self.state = dict(running=True, id=self.id, label=label, total=len(items), done=0, skipped=0,
                              walruses=0, current="", started=time.time(), eta=None, error="",
                              stopped=False, finished=[], steps=steps, step=0, stepText="",
                              stepDone=0, stepTotal=0, small=bool(small))
        threading.Thread(target=self._run, args=(items, redo, groups, force_track, regroup),
                         daemon=True).start()
        return True

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _step(self, text=None, done=0, total=0):
        """Next step of the job (text None: the same step, only its progress)."""
        with self.lock:
            if text is not None:
                self.state["step"] = min(self.state["step"] + 1, max(1, len(self.state.get("steps") or [])))
                self.state["stepText"] = text
                n = len(self.state.get("steps") or [])
                print("\n-- Step %d of %d: %s" % (self.state["step"], n, text), flush=True)
            self.state["stepDone"], self.state["stepTotal"] = done, total

    def _run(self, items, redo, groups, force_track, regroup=()):
        keep_awake(True)
        t_job = time.time()
        print("\n== %s" % self.state["label"])
        try:
            todo = [it for it in items if redo or not os.path.exists(it[2])]
            if len(todo) < len(items):
                self._set(done=len(items) - len(todo), skipped=len(items) - len(todo))
            if items:
                self._step(self.state["steps"][0], len(items) - len(todo), len(items))
            if todo and self.model is None:
                self._set(current="loading the model (a few seconds)...")
                print("   loading the model ...")
                self.load_model()
            t0 = time.time()
            if todo:
                # several frames at once in worker processes (see predict_aero.predict_many)
                tile, overlap = pa.tile_params(self.model)
                n = pa.auto_workers(self.model, len(todo))
                self.workers = n
                if n > 1:
                    print("   %d photos at once (separate processes)" % n)
                    self._set(current="starting %d worker processes..." % n)
                else:
                    self._set(current="predicting %s" % os.path.basename(todo[0][1]))
                day_of = {out: day for day, img, out in todo}
                k = 0
                for out, r, sec in pa.predict_many(self.model, [(out, img, out) for day, img, out in todo],
                                                   tile, overlap, pa.DEFAULTS, n, stop=lambda: self.stop_flag,
                                                   log=lambda m: print("   " + m)):
                    k += 1
                    day, stem = day_of[out], os.path.basename(out)[:-4]
                    with self.lock:
                        self.state["done"] += 1
                        self.state["stepDone"] = self.state["done"]
                        self.state["current"] = "ready: %s/%s" % (day, stem)
                        if r is not None:
                            self.state["walruses"] += r["n"]
                            self.state["finished"].append(dict(day=day, stem=stem, n=r["n"]))
                        self.state["eta"] = (time.time() - t0) / k * (len(todo) - k)
                    print("   [%d/%d] %s/%s  walruses %s  %.1fs" % (k, len(todo), day, stem,
                                                               "?" if r is None else r["n"], sec), flush=True)
                self.workers = 0
                if k < len(todo) and self.stop_flag:
                    self._set(stopped=True)
                    print("   stopped")
            self._set(eta=None)
            # the predicted days split into groups again (the walruses decide which series are groups)
            for day, day_dir in regroup:
                if self.stop_flag:
                    break
                self._step("Find groups (photo series from one point): day %s" % day)
                self._set(current="reading the GPS and comparing the photos of the day...")
                t1 = time.time()

                def progress(k, total, t1=t1):
                    self._step(None, k, total)
                    if k:
                        self._set(eta=(time.time() - t1) / k * (total - k))

                r = ga.group_day(day_dir, log=lambda m: print("   " + m), progress=progress,
                                 stop=lambda: self.stop_flag)
                self._set(eta=None)
                if r is not None:
                    with self.lock:
                        self.state["groups"] = self.state.get("groups", 0) + len(r["groups"])
                        self.state["finished"].append(dict(day=day, groups=len(r["groups"])))
                    # the walrus tracks of the groups that hold a predicted photo
                    mine = {os.path.normcase(img) for d, img, _ in items if d == day}
                    for g, paths in ga.day_groups(day_dir, series_only=True).items():
                        if g and any(os.path.normcase(p) in mine for p in paths):
                            groups = list(groups) + [(day, day_dir, g)]
            # tracks of the touched groups (a day not grouped yet is grouped first)
            if (groups or regroup) and not self.stop_flag:
                self._step("Build walrus tracks")
                self._track(groups, force_track)
        except Exception as e:  # report to the viewer
            traceback.print_exc()
            self._set(error="%s: %s" % (type(e).__name__, e))
            print("\n!! ERROR: %s: %s\n!! Send a screenshot of this window and of the viewer." % (type(e).__name__, e))
        finally:
            keep_awake(False)
            self.workers = 0
            self._set(running=False, current="", eta=None, ended=time.time())
            s = self.state
            print("== %s in %s: %s" % ("stopped" if s.get("stopped") else "error" if s.get("error") else "done",
                                       fmt_sec(time.time() - t_job), s["label"]), flush=True)

    def stop(self):
        self.stop_flag = True

    def _track(self, groups, force):
        """Walrus tracks only within the found groups (photo series from one point), never across
        them. groups: [(day, day_dir, group)] touched by the job; a day without Groups.json is
        grouped first and then all its predicted groups get tracks."""
        say = lambda m: print("   " + m)  # noqa: E731
        todo, new_days, seen = [], set(), set()
        for day, day_dir, g in groups:
            if self.stop_flag:
                break
            if day_dir in new_days or (day_dir, g) in seen:
                continue
            seen.add((day_dir, g))
            if ga.load_groups(day_dir) is None:
                self._set(current="day %s has no groups yet: finding them first..." % day)
                r = ga.group_day(day_dir, log=say, progress=lambda k, n: self._step(None, k, n),
                                 stop=lambda: self.stop_flag)
                if r is None:
                    continue
                new_days.add(day_dir)
                with self.lock:
                    self.state["groups"] = self.state.get("groups", 0) + len(r["groups"])
                    self.state["finished"].append(dict(day=day, groups=len(r["groups"])))
                todo += [(day, day_dir, x, True) for x in day_group_names(day_dir)]
            else:
                todo.append((day, day_dir, g, force))
        todo = [(day, day_dir, g, track_paths(day_dir, g), f) for day, day_dir, g, f in todo]
        todo = [x for x in todo if x[3] and has_pred(x[1], x[3]) and (x[4] or tracks_stale(x[1], x[2], x[3]))]
        if not todo:
            self._set(current="nothing to build: the photos are in no group, or the tracks are up to date")
            print("   nothing to build: the photos are in no group, or the tracks are up to date")
        for k, (day, day_dir, g, paths, f) in enumerate(todo):
            if self.stop_flag:
                break
            self._step(None, k, len(todo))
            self._set(current="group %s of day %s (%d photos)" % (g, day, len(paths)))
            res = ta.track_day_group(day_dir, g, paths, pred_dir=OUT_DIR, out_dir=TRACK_DIR, log=say)
            if res is not None:
                with self.lock:
                    self.state["finished"].append(dict(day=day, track=g, n=len(res["tracks"])))
                    self.state["tracks"] = self.state.get("tracks", 0) + 1
        self._step(None, len(todo), len(todo))
        if self.stop_flag:
            self._set(stopped=True)
    # --- find groups (group_aero): no model needed
    def start_groups(self, label, days, tracks=True):
        """days: [(day_name, day_dir, n_photos)]. Finds the groups of each day (Groups.json),
        then (tracks) builds the walrus tracks of the new groups."""
        steps = []
        for d, _, _ in days:
            steps.append("Find groups (photo series from one point): day %s" % d)
            if tracks:
                steps.append("Build walrus tracks: day %s" % d)
        with self.lock:
            if self.state["running"]:
                return False
            self.id += 1
            self.stop_flag = False
            self.state = dict(running=True, id=self.id, label=label, total=sum(n for _, _, n in days), done=0,
                              skipped=0, walruses=0, current="", started=time.time(), eta=None, error="",
                              stopped=False, finished=[], kind="groups", groups=0, steps=steps, step=0,
                              stepText="", stepDone=0, stepTotal=0, small=False)
        threading.Thread(target=self._run_groups, args=(days, tracks), daemon=True).start()
        return True

    def _run_groups(self, days, tracks=True):
        keep_awake(True)
        t_job = time.time()
        say = lambda m: print("   " + m)  # noqa: E731
        try:
            t0, base = time.time(), 0
            print("\n== %s" % self.state["label"])
            for day, day_dir, n in days:
                if self.stop_flag:
                    break
                self._step("Find groups (photo series from one point): day %s" % day, 0, n)
                self._set(current="reading the GPS and comparing the photos of the day...")

                def progress(k, total, base=base):
                    self._step(None, k, total)
                    with self.lock:
                        done = self.state["done"] = base + k
                        self.state["eta"] = (time.time() - t0) / max(done, 1) * (self.state["total"] - done)

                r = ga.group_day(day_dir, log=say, progress=progress, stop=lambda: self.stop_flag)
                base += n
                self._set(eta=None)
                if r is None:
                    continue
                with self.lock:
                    self.state["groups"] += len(r["groups"])
                    self.state["finished"].append(dict(day=day, groups=len(r["groups"])))
                if self.stop_flag or not tracks:
                    continue
                self._step("Build walrus tracks: day %s" % day)
                self._track([(day, day_dir, g) for g in day_group_names(day_dir)], True)
            if self.stop_flag:
                self._set(stopped=True)
                print("   stopped")
        except Exception as e:  # report to the viewer
            traceback.print_exc()
            self._set(error="%s: %s" % (type(e).__name__, e))
            print("\n!! ERROR: %s: %s\n!! Send a screenshot of this window and of the viewer." % (type(e).__name__, e))
        finally:
            keep_awake(False)
            self._set(running=False, current="", eta=None, ended=time.time())
            s = self.state
            print("== %s in %s: %s" % ("stopped" if s.get("stopped") else "error" if s.get("error") else "done",
                                       fmt_sec(time.time() - t_job), s["label"]), flush=True)

def fmt_sec(sec):
    sec = int(round(sec))
    return "%d min %02d s" % (sec // 60, sec % 60) if sec >= 60 else "%d s" % sec


def keep_awake(on):
    """While a job runs Windows does not go to sleep (the screen may still turn off).
    Holds for the calling thread only and ends with it; nothing in Windows settings changes."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


JOB = Job()


def day_dir_of(day):
    if not safe_name(day):
        raise ValueError("bad day")
    d = resolve(day)
    if not d or not os.path.isdir(d):
        raise ValueError("day not found")
    return d


def collect(day, group, files, scope):
    """-> (label, items [(day, img, out)], groups to track [(day, day_dir, group)], redo).
    Single / selected frames are always predicted again; group, day and all skip finished
    frames and then build the tracks."""
    if scope == "all":
        if not os.path.isdir(ROOT):
            raise ValueError("data folder not found: %s" % ROOT)
        items, groups = [], []
        for day_dir in pa.list_days(ROOT):
            d = os.path.basename(day_dir)
            imgs = pa.list_day_images(day_dir)
            items += [(d, p, os.path.join(day_dir, OUT_DIR, pa.out_stem(day_dir, p) + ".txt")) for p in imgs]
            groups += [(d, day_dir, g) for g in day_group_names(day_dir)]
        return "all days", items, groups, False
    day_dir = day_dir_of(day)

    def mk(imgs):
        return [(day, p, os.path.join(day_dir, OUT_DIR, pa.out_stem(day_dir, p) + ".txt")) for p in imgs]

    if scope == "day":
        imgs = pa.list_day_images(day_dir)
        return "day %s" % day, mk(imgs), [(day, day_dir, g) for g in day_group_names(day_dir)], False
    if scope == "group":
        if group and not safe_name(group):
            raise ValueError("bad group")
        imgs = ga.day_groups(day_dir).get(group or "", [])   # found groups (Groups.json) or folders
        return "group %s / %s" % (day, group or "-"), mk(imgs), [(day, day_dir, group or "")], False
    if scope == "frames":
        # files: paths relative to the day, e.g. "03/S1002247.JPG"
        if not files:
            raise ValueError("no frames")
        imgs = []
        for f in files:
            parts = [p for p in str(f).split("/") if p]
            if not parts or not all(safe_name(p) for p in parts) or any(pa.is_skip(p) for p in parts[:-1]):
                raise ValueError("bad file name")
            p = resolve(day + "/" + "/".join(parts))
            if p and os.path.isfile(p) and p.lower().endswith(pa.IMG_EXT):
                imgs.append(p)
        label = "frame %s" % os.path.basename(imgs[0]) if len(imgs) == 1 else "%d frames" % len(imgs)
        return label, mk(imgs), [], True
    raise ValueError("bad scope")


# ----------------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    server_version = "wlrs/1"

    def log_message(self, fmt, *args):  # keep the console for prediction progress
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _file(self, path, ctype=None, cache=False):
        try:
            f = open(path, "rb")
        except OSError:
            return self._json({"error": "not found"}, 404)
        with f:
            size = os.fstat(f.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            try:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
            except (ConnectionError, OSError):
                pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = q.get("p", [""])[0]
        if u.path in ("/", "/viewer.html"):
            return self._file(os.path.join(HERE, "viewer.html"), "text/html; charset=utf-8")
        if u.path == "/api/info":
            meta = {}
            try:
                with open(os.path.splitext(MODEL_PATH)[0] + ".json", encoding="utf-8") as f:
                    meta = json.load(f)
            except OSError:
                pass
            return self._json(dict(root_info(), model=os.path.basename(MODEL_PATH), draft=bool(meta.get("draft")),
                                   out=OUT_DIR, track=TRACK_DIR, viewConf=VIEW_CONF, params=pa.DEFAULTS))
        if u.path == "/api/status":
            return self._json(JOB.status(int(q.get("since", ["0"])[0] or 0)))
        if u.path == "/fs/list":
            d = resolve(p)
            if not d or not os.path.isdir(d):
                return self._json({"error": "not found"}, 404)
            out = []
            with os.scandir(d) as it:
                for e in it:
                    try:
                        out.append({"n": e.name, "d": e.is_dir()})
                    except OSError:
                        pass
            return self._json(out)
        if u.path == "/fs/file":
            f = resolve(p)
            if not f or not os.path.isfile(f):
                return self._json({"error": "not found"}, 404)
            # images never change; predictions and tracks do
            return self._file(f, cache=f.lower().endswith(pa.IMG_EXT))
        if u.path == "/fs/thumb":
            # icon of the photo p (day/folder/name): thumbs/..., made from the photo when missing
            f = resolve(p)
            if not f or not os.path.isfile(f) or not f.lower().endswith(pa.IMG_EXT) or f == ROOT:
                return self._json({"error": "not found"}, 404)
            nested, flat = thumb_paths(f)
            for t in (nested, flat):
                if os.path.isfile(t):
                    return self._file(t, "image/jpeg", cache=True)
            try:
                b = make_thumb(f, nested)
            except Exception as e:            # a broken photo: no icon
                print(" icon of %s: %s" % (p, e))
                b = None
            if b is None:
                return self._json({"error": "cannot read the photo"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            try:
                self.wfile.write(b)
            except (ConnectionError, OSError):
                pass
            return
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        # only the viewer page itself may start/stop jobs (no cross-site requests)
        origin = self.headers.get("Origin")
        if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
            return self._json({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if u.path == "/api/predict":
            try:
                label, items, groups, redo = collect(body.get("day"), body.get("group") or "", body.get("files"),
                                                     body.get("scope"))
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            if not items:
                return self._json({"error": "no frames"}, 400)
            # regroup: the viewer's Predict button — afterwards the day is split into groups again and the
            # walrus tracks are built; not for a few photos (SMALL_JOB): that would take far longer than them
            small = bool(body.get("regroup")) and len(items) <= SMALL_JOB
            regroup = sorted({(d, os.path.dirname(os.path.dirname(out))) for d, _, out in items}) \
                if body.get("regroup") and not small else None
            if not JOB.start("Predict: " + label, items, redo, groups, regroup=regroup, small=small):
                return self._json({"error": "another job is running"}, 409)
            return self._json({"ok": True, "total": len(items)})
        if u.path == "/api/track":
            # Build tracks button: all groups of a day (scope "day"), or one group
            try:
                day = body.get("day")
                day_dir = day_dir_of(day)
                g = body.get("group") or ""
                if g and not safe_name(g):
                    raise ValueError("bad group")
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            if body.get("scope") == "day":
                if ga.load_groups(day_dir) is None:
                    return self._json({"error": "This day has no groups yet: press Find groups first."}, 400)
                label, todo = "Build tracks: day %s" % day, [(day, day_dir, x) for x in day_group_names(day_dir)]
            else:
                label, todo = "Build tracks: %s / %s" % (day, g or "-"), [(day, day_dir, g)]
            if not JOB.start(label, [], False, todo, force_track=True):
                return self._json({"error": "another job is running"}, 409)
            return self._json({"ok": True})
        if u.path == "/api/groups":
            # find the groups (photo series of one hover point) of one day or of all days
            try:
                if body.get("scope") == "all":
                    if not os.path.isdir(ROOT):
                        raise ValueError("data folder not found: %s" % ROOT)
                    dirs, label = pa.list_days(ROOT), "Find groups: all days"
                else:
                    dirs, label = [day_dir_of(body.get("day"))], "Find groups: day %s" % body.get("day")
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            days = [(os.path.basename(d), d, len(pa.list_day_images(d))) for d in dirs]
            days = [x for x in days if x[2]]
            if not days:
                return self._json({"error": "no photos"}, 400)
            if not JOB.start_groups(label, days, tracks=body.get("tracks", True) is not False):
                return self._json({"error": "another job is running"}, 409)
            return self._json({"ok": True, "total": sum(x[2] for x in days)})
        if u.path == "/api/stop":
            JOB.stop()
            return self._json({"ok": True})
        if u.path == "/api/choose_root":
            # first item of the viewer's Day list: another data folder, by the Windows folder dialog,
            # or typed by the user when the dialog cannot be shown (body "path")
            if JOB.state["running"]:
                return self._json({"error": "A prediction is running: wait for it to finish or press Stop."}, 409)
            p = str(body.get("path") or "").strip().strip('"')
            if not p:
                try:
                    p = fd.choose_folder(ROOT)
                except Exception as e:
                    traceback.print_exc()
                    return self._json({"error": "Folder dialog: %s" % e, "dialogFailed": True}, 500)
                if not p:
                    return self._json({"ok": False, "cancelled": True})
            if not os.path.isdir(p):
                return self._json({"error": "Folder not found: %s" % p}, 400)
            if JOB.state["running"]:
                return self._json({"error": "A prediction is running: wait for it to finish or press Stop."}, 409)
            set_root(p)
            return self._json(dict(root_info(), ok=True))
        if u.path == "/api/sexage":
            # sex-age status of one walrus (viewer: right click on it) -> <day>/Track/SexAge.json
            try:
                import sexage_aero as sx
                day_dir = day_dir_of(body.get("day"))
                g, frame = body.get("group") or "", str(body.get("frame") or "")
                if (g and not safe_name(g)) or not safe_name(frame):
                    raise ValueError("bad group or photo")
                cls = body.get("cls")
                wid = body.get("id")
                d = sx.set_status(day_dir, g, int(body.get("track") or 0), frame, float(body.get("x")),
                                  float(body.get("y")), None if cls is None else int(cls),
                                  None if wid is None else int(wid), pred_dir=OUT_DIR, track_dir=TRACK_DIR)
            except (ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:
                traceback.print_exc()
                return self._json({"error": "%s: %s" % (type(e).__name__, e)}, 500)
            return self._json({"ok": True, "data": d})
        if u.path == "/api/to_label":
            # copy frames (+ their prediction as a starting point) to <ROOT>\Labeling for labeling\WLRS_LABEL.bat
            try:
                import label_data as ld          # labeling\label_data.py
                _, items, _, _ = collect(body.get("day"), "", body.get("files"), "frames")
                res = ld.add_frames(ROOT, body.get("day"), [img for _, img, _ in items], pred_dir=OUT_DIR)
            except IndexError:                      # none of the files exists
                return self._json({"error": "frame not found"}, 400)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:
                traceback.print_exc()
                return self._json({"error": "%s: %s" % (type(e).__name__, e)}, 500)
            return self._json({"ok": True, "frames": res, "dir": ld.lab_dir(ROOT)})
        return self._json({"error": "not found"}, 404)


def _quiet(fn):
    try:
        fn()
    except Exception:
        traceback.print_exc()          # shown in the console; the viewer shows JOB.device = error


def main():
    global ROOT
    ap = argparse.ArgumentParser(description="WLRS AERO viewer with Predict buttons (local server).")
    ap.add_argument("root", nargs="?", default=None,
                    help="data folder; default: the one chosen last time, else D:\\WLRS\\CompositionSurveys")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    ROOT = os.path.abspath(a.root or fd.load_root() or r"D:\WLRS\CompositionSurveys")
    if not os.path.isdir(ROOT):     # e.g. the default on a new computer: the viewer asks for the folder
        print(" Folder not found: %s\n Choose the data folder in the viewer: Day list -> Choose data folder..." % ROOT)
    if not os.path.exists(MODEL_PATH):
        sys.exit("Model not found: %s" % MODEL_PATH)
    srv = None
    for port in range(a.port, a.port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if srv is None:
        sys.exit("No free port")
    srv.daemon_threads = True
    url = "http://127.0.0.1:%d/" % srv.server_address[1]
    print("=" * 70)
    print(" WLRS AERO viewer:  %s" % url)
    print(" folder: %s" % ROOT)
    print(" Keep this window open while you work. Close it to stop.")
    print("=" * 70)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    # load the model now, so the first prediction starts at once
    threading.Thread(target=lambda: _quiet(JOB.load_model), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

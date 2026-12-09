# -*- coding: utf-8 -*-
"""
WLRS AERO labelling program: local server for label.html (started by labeling\\WLRS_LABEL.bat
through app\\launcher.ps1). Listens on 127.0.0.1 only (this computer).

  python label_server.py [ROOT] [--port 8770] [--no-browser]
  ROOT default: the folder chosen last with the page's Folder… button (while the viewer keeps its data
  folder), else the viewer's data folder, else D:\\WLRS\\CompositionSurveys. The labelling folder is
  ROOT\\Labeling; Folder… switches to another one (the data folder, or the Labeling folder itself).

Serves the frames of the labelling folder, their photos, pre-labels (the model's prediction)
and labels, and saves the labels the user draws. Frames get into the labelling folder with the
viewer's "To labelling" button (WLRS_AERO.bat).
"""
import argparse
import json
import mimetypes
import os
import shutil
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))           # ...\WLRS_AERO\labeling
BASE = os.path.dirname(HERE)                                # ...\WLRS_AERO
APP = os.path.join(BASE, "app")
sys.path.insert(0, HERE)        # the embedded Python does not add the script's folder by itself
sys.path.insert(1, APP)
import label_data as ld  # noqa: E402

ROOT = None
MODELS = os.path.join(BASE, "models")


def set_root(path):
    """Work on another data folder (the page's Folder… button); the Labeling folder itself may be given
    too. Remembered for the next start of the labelling program (the viewer keeps its own folder)."""
    global ROOT
    path = os.path.abspath(path)
    if os.path.basename(path).lower() == ld.LABEL_DIR.lower():
        path = os.path.dirname(path)
    ROOT = path
    try:
        import folder_dialog as fd
        fd.save_label_root(ROOT)
    except Exception:
        pass
    print(" folder: %s" % ld.lab_dir(ROOT), flush=True)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    server_version = "wlrs-label/1"

    def log_message(self, fmt, *args):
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

    def _stem(self, q):
        s = q.get("stem", [""])[0]
        if not ld.safe_stem(s):
            raise ValueError("bad stem")
        return s

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/label.html"):
                return self._file(os.path.join(HERE, "label.html"), "text/html; charset=utf-8")
            if u.path == "/api/info":
                meta = read_json(os.path.join(MODELS, "walrus_seg.json"), {})
                return self._json(dict(label=True, root=ROOT, dir=ld.lab_dir(ROOT), exists=os.path.isdir(ROOT),
                                       model=meta))
            if u.path == "/api/frames":
                return self._json(ld.list_frames(ROOT))
            if u.path == "/api/frame":
                stem = self._stem(q)
                lab = ld.read_polys(os.path.join(ld.sub(ROOT, "labels"), stem + ".txt"))
                pre = ld.read_polys(os.path.join(ld.sub(ROOT, "prelabels"), stem + ".txt"), with_conf=True)
                pre, big = ld.drop_too_big(pre)     # patches of sea, surf, sand: neither start nor hints
                st = ld.load_state(ROOT).get(stem, {})
                return self._json(dict(stem=stem, labels=lab, pre=pre, big=big, done=bool(st.get("done")),
                                       hand=st.get("hand") or [], deleted=st.get("deleted") or []))
            if u.path == "/img":
                p = ld.image_path(ROOT, self._stem(q))
                return self._file(p, cache=True) if p else self._json({"error": "not found"}, 404)
            if u.path == "/thumb":
                return self._thumb(self._stem(q))
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        return self._json({"error": "not found"}, 404)

    def _thumb(self, stem):
        tp = os.path.join(ld.lab_dir(ROOT), ".thumbs", stem + ".jpg")
        if not os.path.exists(tp):
            p = ld.image_path(ROOT, stem)
            if not p:
                return self._json({"error": "not found"}, 404)
            import cv2
            import numpy as np
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
            if im is None:
                return self._json({"error": "unreadable"}, 404)
            h, w = im.shape[:2]
            im = cv2.resize(im, (160, max(1, int(round(160 * h / w)))), interpolation=cv2.INTER_AREA)
            os.makedirs(os.path.dirname(tp), exist_ok=True)
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(tp)
        return self._file(tp, "image/jpeg", cache=True)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        origin = self.headers.get("Origin")       # only the page itself (no cross-site requests)
        if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
            return self._json({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        try:
            return self._post(u.path, body)
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            return self._json({"error": "%s: %s" % (type(e).__name__, e)}, 500)

    def _post(self, path, b):
        if path == "/api/choose_root":
            # another data folder: by the Windows folder dialog (or a path given by a script)
            p = (b.get("path") or "").strip().strip('"')
            if not p:
                import folder_dialog as fd
                try:
                    p = fd.choose_folder(ROOT, "Choose the data folder (the survey folder with the Labeling "
                                               "folder in it) or the Labeling folder itself")
                except Exception as e:
                    traceback.print_exc()
                    return self._json({"error": "Folder dialog: %s" % e}, 500)
                if not p:
                    return self._json({"ok": True, "cancelled": True})
            if not os.path.isdir(p):
                raise ValueError("Folder not found: %s" % p)
            set_root(p)
            return self._json({"ok": True, "root": ROOT, "dir": ld.lab_dir(ROOT)})
        if path == "/api/save":
            stem = b.get("stem", "")
            if not ld.safe_stem(stem) or not ld.image_path(ROOT, stem):
                raise ValueError("bad stem")
            polys = b.get("polys")
            info = {}
            if polys is not None:
                polys = [[float(v) for v in p] for p in polys]
                ld.write_polys(os.path.join(ld.sub(ROOT, "labels"), stem + ".txt"), polys)
                n = sum(1 for p in polys if len(p) >= 6)          # lines written (write_polys skips the rest)
                if "hand" in b:                                    # which lines were drawn by hand
                    info["hand"] = sorted({int(k) for k in b["hand"] if 0 <= int(k) < n})
            if "deleted" in b:                                     # deleted predictions: no hints for them
                info["deleted"] = [[round(float(v), 5) for v in d[:4]] for d in b["deleted"] if len(d) >= 4]
            if "done" in b:
                info["done"] = bool(b["done"])
            if info:
                ld.set_info(ROOT, stem, **info)
            return self._json({"ok": True})
        if path == "/api/remove":
            stem = b.get("stem", "")
            if not ld.safe_stem(stem):
                raise ValueError("bad stem")
            files = [ld.image_path(ROOT, stem)] + [os.path.join(ld.sub(ROOT, d), stem + ".txt")
                                                   for d in ("labels", "prelabels")]
            for f in files:
                if f and os.path.exists(f) and not ld.recycle(f):
                    raise ValueError("could not move %s to the Recycle Bin" % os.path.basename(f))
            ld.set_info(ROOT, stem, done=False, hand=[], deleted=[])     # a copy made later starts afresh
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description="WLRS AERO labelling program (local server).")
    ap.add_argument("root", nargs="?", default=None,
                    help="data folder; default: the one chosen last with Folder… in the page, "
                         "else the viewer's one, else D:\\WLRS\\CompositionSurveys")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    try:
        import folder_dialog as fd
        last, mine = fd.load_root(), fd.load_label_root()
    except Exception:
        last = mine = None
    # the launcher gives the viewer's data folder: the one chosen here (Folder…) is used instead, as long
    # as the viewer has kept its folder; a different folder given on the command line is used as it is
    same = lambda p, q: bool(p and q) and os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(q))
    if mine and (not a.root or same(a.root, last)):
        a.root = mine
    ROOT = os.path.abspath(a.root or last or r"D:\WLRS\CompositionSurveys")
    if os.path.basename(ROOT).lower() == ld.LABEL_DIR.lower():      # the Labeling folder itself was given
        ROOT = os.path.dirname(ROOT)
    if not os.path.isdir(ROOT):     # the page says so: choose another one there (Folder… at the top)
        print(" Folder not found: %s\n Choose the data folder in the page: Folder... at the top." % ROOT)
    srv = None
    for port in range(a.port, a.port + 30):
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
    print(" WLRS AERO labelling:  %s" % url)
    print(" folder: %s" % ld.lab_dir(ROOT))
    print(" Keep this window open while you work. Close it to stop.")
    print("=" * 70)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

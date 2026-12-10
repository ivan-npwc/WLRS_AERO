# -*- coding: utf-8 -*-
"""
Windows "choose folder" dialog for the local servers (the browser cannot give a folder path).

The program's own Python has no tkinter, so the standard Windows folder dialog (the Explorer
style one, IFileOpenDialog with FOS_PICKFOLDERS) is shown by Windows PowerShell, which every
Windows has. An invisible top-most owner window keeps the dialog in front of the browser.

  choose_folder(start, title) -> path, or None when cancelled

The remembered data folder (the last one chosen) is kept in <program folder>\\app\\settings.json
(also read by launcher.ps1 and labeling\\label_server.py):
  load_root() / save_root(path)
and the labelling program's own choice (its Folder… button), valid while the viewer keeps its folder:
  load_label_root() / save_label_root(path)
"""
import base64
import json
import os
import subprocess
import threading

import winfs

HERE = os.path.dirname(os.path.abspath(__file__))                      # ...\WLRS_AERO\app
SETTINGS = os.path.join(HERE, "settings.json")
_lock = threading.Lock()          # one folder dialog at a time
_slock = threading.Lock()         # settings.json

_PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class WlrsFolderPicker {
  [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")] class FileOpenDialogCls {}
  [ComImport, Guid("42f85136-db7e-439c-85f1-e4075d135fc8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IFileDialog {
    [PreserveSig] int Show(IntPtr parent);
    void SetFileTypes(); void SetFileTypeIndex(); void GetFileTypeIndex(); void Advise(); void Unadvise();
    void SetOptions(uint fos); void GetOptions(out uint fos);
    void SetDefaultFolder(IShellItem psi); void SetFolder(IShellItem psi);
    void GetFolder(); void GetCurrentSelection();
    void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name); void GetFileName();
    void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
    void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text); void SetFileNameLabel();
    void GetResult(out IShellItem psi);
  }
  [ComImport, Guid("43826d1e-e718-42ee-bc55-a1e261c37bfe"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IShellItem {
    void BindToHandler(); void GetParent();
    void GetDisplayName(uint sigdn, [MarshalAs(UnmanagedType.LPWStr)] out string name);
  }
  [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = false)]
  static extern void SHCreateItemFromParsingName(string path, IntPtr pbc,
    [MarshalAs(UnmanagedType.LPStruct)] Guid riid, out IShellItem item);
  public static string Pick(IntPtr owner, string start, string title) {
    var d = (IFileDialog)new FileOpenDialogCls();
    d.SetOptions(0x20 | 0x40 | 0x800);            // pick folders, file system only, must exist
    d.SetTitle(title);
    if (!String.IsNullOrEmpty(start) && System.IO.Directory.Exists(start)) {
      try { IShellItem s; SHCreateItemFromParsingName(start, IntPtr.Zero, typeof(IShellItem).GUID, out s); d.SetFolder(s); }
      catch { }
    }
    if (d.Show(owner) != 0) return null;           // cancelled
    IShellItem r; d.GetResult(out r);
    string path; r.GetDisplayName(0x80058000, out path);   // SIGDN_FILESYSPATH
    return path;
  }
}
'@
$f = New-Object System.Windows.Forms.Form
$f.TopMost = $true; $f.ShowInTaskbar = $false; $f.Opacity = 0
$f.FormBorderStyle = 'None'; $f.StartPosition = 'Manual'
$wa = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea      # the dialog opens over its owner: the middle
$f.Location = New-Object System.Drawing.Point(($wa.X + $wa.Width / 2), ($wa.Y + $wa.Height / 2)); $f.Size = New-Object System.Drawing.Size(1, 1)
$f.Show(); $f.Activate()
$p = [WlrsFolderPicker]::Pick($f.Handle, $env:WLRS_START, $env:WLRS_TITLE)
$f.Close()
if ($p) { [Console]::Out.Write('OK:' + $p) } else { [Console]::Out.Write('CANCEL') }
"""


def choose_folder(start="", title="Choose the data folder (the folder with the day folders)"):
    """Show the dialog (one at a time); returns the chosen folder, or None when cancelled.
    Raises RuntimeError when the dialog could not be shown."""
    if os.name != "nt":
        raise RuntimeError("the folder dialog needs Windows")
    env = dict(os.environ, WLRS_START=start or "", WLRS_TITLE=title)
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass",
           "-EncodedCommand", base64.b64encode(_PS.encode("utf-16-le")).decode("ascii")]
    with _lock:
        r = subprocess.run(cmd, capture_output=True, env=env, creationflags=0x08000000)   # no console
    out = r.stdout.decode("utf-8", "replace").strip()
    if out.startswith("OK:"):
        return out[3:]
    if out == "CANCEL":
        return None
    raise RuntimeError((r.stderr.decode("utf-8", "replace").strip() or out or "no answer")[-400:])


def _read():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(**kv):
    """Change some settings (ignored when the program folder is read-only)."""
    try:
        with _slock:
            s = _read()
            s.update(kv)
            tmp = SETTINGS + ".part"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(s, f, ensure_ascii=False, indent=1)
            winfs.replace(tmp, SETTINGS)
        return True
    except OSError:
        return False


def load_root():
    """The data folder chosen last time, if it still exists."""
    p = _read().get("root")
    return p if isinstance(p, str) and os.path.isdir(p) else None


def save_root(path):
    """Remember the data folder."""
    return _save(root=path)


def load_label_root():
    """The data folder chosen last in the labelling program (its Folder… button), while the viewer's data
    folder is still the one it was chosen with (after the viewer has switched, the labelling program
    follows the viewer again); None otherwise."""
    s = _read()
    p = s.get("label_root")
    if isinstance(p, str) and os.path.isdir(p) and s.get("label_for") == s.get("root"):
        return p
    return None


def save_label_root(path):
    """Remember the labelling program's data folder (the viewer's own one is not changed)."""
    return _save(label_root=path, label_for=_read().get("root"))

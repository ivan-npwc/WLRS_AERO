# WLRS AERO

WLRS AERO is a Windows program for **aerial (drone) surveys of walrus haul-outs**. It finds every walrus on
the survey photos with a neural network, follows each animal through the photo series taken from one point,
and lets a person give each walrus its **sex-age status** by hand. Frames whose outlines need correcting can
be sent to a small **labelling program** and corrected there.

Everything runs on your own computer, in the web browser (Chrome or Edge). Nothing is sent anywhere: the
program's small local server listens on `127.0.0.1` only. The internet is needed once, at the very first start,
to install the program's own Python into the program folder.

What it does:

- **Viewer** for survey days: photos, walrus masks, counts per photo, zoom and pan, photo icons.
- **Predict**: walrus segmentation (outline + confidence of every walrus) on the graphics card or the processor,
  several photos at once.
- **Groups**: splits a day into photo series taken while the drone hangs over one point.
- **Walrus tracks**: the same walrus gets the same colour on every photo of its series.
- **Sex-age status**: right click on a walrus and pick its category; the status follows the walrus on every
  photo of its track.
- **To labelling** and the **labelling program** (`labeling\WLRS_LABEL.bat`): copy chosen photos with their
  prediction to a labelling folder and correct the walrus outlines by hand.

> **The model is preliminary.** It was trained on the hand-labelled walruses of **a single survey photo**. On
> other days, places and light it misses walruses and takes stones, shadows or surf for walruses more often. If
> it needs retraining for your surveys, write to the author at **ivan@npwc.us** and send your labelled frames:
> see [Retraining the model](#retraining-the-model-send-your-labelled-frames).

---

## Contents

1. [Folder layout of the program](#folder-layout-of-the-program)
2. [Requirements](#requirements)
3. [Installation and first start](#installation-and-first-start)
4. [Your survey data: what the program expects](#your-survey-data-what-the-program-expects)
5. [Graphics card (GPU) or processor (CPU)](#graphics-card-gpu-or-processor-cpu)
6. [The viewer](#the-viewer)
7. [Predict](#predict)
8. [Groups: photo series from one point](#groups-photo-series-from-one-point)
9. [Walrus tracks and following a walrus](#walrus-tracks-and-following-a-walrus)
10. [Sex-age status (right click on a walrus)](#sex-age-status-right-click-on-a-walrus)
11. [To labelling and the labelling program](#to-labelling-and-the-labelling-program)
12. [Files the program writes](#files-the-program-writes)
13. [Model and method](#model-and-method)
14. [Speed](#speed)
15. [Command line](#command-line)
16. [The viewer without the server](#the-viewer-without-the-server)
17. [Troubleshooting](#troubleshooting)
18. [For developers](#for-developers)

---

## Folder layout of the program

```
WLRS_AERO\
  WLRS_AERO.bat          start the viewer (double click)
  README.md              this guide
  .gitignore
  app\                   the viewer and the prediction code
    viewer.html            the viewer page
    wlrs_server.py         local server of the viewer (Predict, groups, tracks, sex-age, To labelling)
    predict_aero.py        walrus prediction (tiled segmentation, ONNX Runtime)
    group_aero.py          splitting a day into photo series from one point
    track_aero.py          walrus tracks within a group
    sexage_aero.py         sex-age status of the walruses
    folder_dialog.py       the Windows "choose folder" dialog
    launcher.ps1           starts the server; shows the first start page while Python is missing
    setup_python.ps1       installs the program's own Python (first start page)
    settings.json          the data folder chosen last time, and the labelling program's own choice (appears
                           when one is chosen; not in git)
  labeling\              the labelling program
    WLRS_LABEL.bat         start the labelling program (double click)
    label.html             the labelling page
    label_server.py        local server of the labelling page
    label_data.py          the labelling folder and its files (also used by "To labelling")
  models\
    walrus_seg.onnx        the walrus segmentation model (about 42 MB)
    walrus_seg.json        its settings (tile size, input size, ...)
  python\                the program's own Python; appears after the first start (not in git)
```

Only `WLRS_AERO.bat` (and this guide) are at the top. You never need to open `app\` or `python\`.

---

## Requirements

- **Windows 10 or 11, 64-bit.** Folders with non-Latin (e.g. Cyrillic) names work.
- **Chrome or Microsoft Edge** (an up-to-date version).
- **Internet once**, for the first start: about 100 MB is downloaded, about 360 MB on disk.
- **Disk:** the program needs about 0.4 GB. Predictions, tracks and icons are small text, JSON and JPEG
  files next to your photos.
- **Memory:** each photo predicted at a time needs about 1 GB; the program predicts as many photos at once as
  the free memory allows (see [Speed](#speed)).
- **Graphics card: optional.** Any DirectX 12 card (NVIDIA, AMD or Intel) can make the prediction 2–3× faster;
  without one the processor does the work.
- No administrator rights, nothing is installed into Windows.

---

## Installation and first start

### 1. Get the program

Either download the repository as a ZIP (on GitHub: **Code → Download ZIP**) and unpack it anywhere, e.g.
`C:\Programs\WLRS_AERO`, or clone it:

```
git clone <repository address> WLRS_AERO
```

The folder may have any name and be anywhere (also on a network or USB drive); the program finds its files
relative to itself.

> **ZIP from the internet:** before unpacking, right-click the ZIP → **Properties** → tick **Unblock** →
> OK. Otherwise Windows may ask "Do you want to run this file?" every time you start a `.bat` file.

### 2. First start: install the components

1. Double-click **`WLRS_AERO.bat`**. A black console window opens: **keep it open** while you work, it is the
   program. Closing it stops the program.
2. The browser opens a **first start** page with an **Install components** button. Click it.
3. The program downloads and installs into the program folder (`python\`):
   - Python 3.12 (embeddable package, from python.org),
   - pip (from bootstrap.pypa.io),
   - numpy, OpenCV (headless), ONNX Runtime with graphics card support (DirectML) and the Visual C++
     runtime files ONNX Runtime needs (from pypi.org).

   About 100 MB, 1–2 minutes. The page shows the installation log.
4. When it is done, the page switches to the viewer by itself.

If the components are ever damaged (or the `python` folder is deleted), the first start page appears again
and the same button repairs them. If ONNX Runtime with graphics card support cannot be installed, the
processor-only version is installed instead.

### 3. Next starts

Double-click `WLRS_AERO.bat`; the viewer opens in the browser within a few seconds. The console window shows
the address (`http://127.0.0.1:8770/`; the next free port if 8770 is busy, so several copies can run at once).
You can close the browser tab and open the address again while the console window is open.

### 4. Copying to other computers

After the first start the whole `WLRS_AERO` folder (with `python\`) can be copied to other Windows computers as
it is: nothing has to be installed there and no internet is needed. On each computer the program decides by
itself whether to use the graphics card.

### 5. Updating and removing

- **Update:** replace everything except `python\` and `app\settings.json` with the new version (or
  `git pull`). Close the program first.
- **Remove:** close the program and delete the `WLRS_AERO` folder. Nothing else was installed. Your survey
  folders keep the files the program wrote there (see [Files the program writes](#files-the-program-writes)).

---

## Your survey data: what the program expects

The **data folder** (survey folder) holds one folder per **survey day**; each day holds folders with photos:

```
D:\WLRS\CompositionSurveys\              data folder
  20250916T2138AK_UA\                    a survey day (any name)
    05\S1004851.JPG ...                  a folder with photos (e.g. one flight)
    06\S1005012.JPG ...
  20250917T0512AK_UA\
    ...
```

- Photos: **JPG, PNG or TIF**. DNG (raw), LRV and `.TS` video files are skipped. Days without photo folders
  (video only) are skipped.
- Folders named `thumbs`, `labels`, `Track`, `Predict…`, `crops`, `check` are not photo folders; a folder named
  `Labeling` in the data folder is the labelling folder, not a day.
- **Photo metadata (EXIF)** is used to split a day into groups: time taken, GPS position and altitude, focal
  length (zoom). Without GPS the program groups by image matching alone.
- The program **never moves, renames or changes your photos.** It only adds its own files and folders (see
  [Files the program writes](#files-the-program-writes)). Files of other programs in the day folders (for
  example `labels\`, `categories.csv`, `.seal_state.rds`) are not touched.

### Choosing the data folder

In the viewer, the first item of the **Day** list is **Choose data folder…**: it opens the Windows folder
dialog. Pick the folder that holds the day folders. The program remembers it (`app\settings.json`) and opens it
next time; the labelling program uses the same folder. Hover over the Day list to see the current folder.
Another folder cannot be chosen while a prediction runs.

At the very first start the folder is `D:\WLRS\CompositionSurveys`; if it does not exist, start with the folder
given once on the command line (it is then used until you choose another):

```
WLRS_AERO.bat E:\path\to\surveys
```

---

## Graphics card (GPU) or processor (CPU)

When the program starts it tries every graphics card of the computer (NVIDIA, AMD or Intel, DirectX 12) on a
test tile, and uses one only if it gives **the same result as the processor and is clearly faster**. Otherwise
the processor is used: no graphics card, a weak built-in one, a virtual machine or remote desktop, an old
driver. If the graphics card fails during a prediction, the work goes on on the processor.

The viewer shows the choice under **Predict**: `Compute: GPU (…)` or `Compute: CPU (…)`; hover over it to see
why. The choice can be forced (`--device gpu|cpu` or the environment variable `WLRS_DEVICE=gpu|cpu`, see
[Command line](#command-line)).

A laptop should be plugged in: on battery the graphics card is much slower.

A `WLRS_AERO` folder installed before graphics card support was added (before Dec 2026) predicts on the
processor only. To add it: close the program, delete the `python` folder and start `WLRS_AERO.bat` again.

---

## The viewer

The left panel holds the lists and buttons, the right part shows the photo. The panel can be made wider by
dragging its right edge. The panel has no explanatory text: hover over any button, list or group header for a
tooltip.

### Day and Group

- **Day** (first list): the survey days of the data folder. Picking one lists its photos with the **number of
  walruses** on each (at the current confidence, see below). First item: **Choose data folder…**.
- **Group** (second list): the groups of the day (photo series from one point, see
  [Groups](#groups-photo-series-from-one-point)), **all photos** or **not in a group**. The photo list then shows
  only that group. While the day has no groups the Group list is empty and the photo list shows the folders.
- The header of a group in the photo list shows its point, frames, overview frames and the typical number of
  confident walruses per photo; hover over it for time, zoom, GPS and height.

### Photo icons

The icons of the photo list are the files in `<day>\thumbs\` (300 px wide JPEG, the same as the earlier survey
software made them). They load as the list scrolls to them. A missing icon is made from the photo the first time
it is shown (about 0.1 s) and saved to `thumbs\<folder>\` for next time, so a new survey day needs no
preparation.

### Display (click the title to open or close; the settings are kept for the next start)

- **Show**: all photos / photos with walruses / photos not predicted yet.
- **masks** (`M`): the walrus masks on or off.
- **walrus tracks** (`T`): each walrus in its own colour (see
  [Walrus tracks](#walrus-tracks-and-following-a-walrus)); with it the **walrus list** appears.
- **keep zoom**: keeps the zoom and position while you go through the photos.
- **Opacity** of the masks (0% = outlines only), for **all** masks including the followed walrus, so the
  animal under the mask stays visible; the square next to it sets the **colour** of the masks.
- **Confidence**: hides walruses below this confidence (default 0.5); the counts in the list follow it.
- **Size ≤ 2.5×**: hides masks that are too big to be a walrus: patches of sea, surf, sand or tundra (see
  [Size limit](#size-limit-patches-of-sea-surf-sand)). The overlay says how many are hidden on the photo
  (`Walruses: 2452 (3 too big hidden)`); the counts in the list follow it. Right end of the slider: **off**
  (everything is shown).

### Mouse and keys

| Action | Mouse / key |
|---|---|
| zoom | mouse wheel |
| pan | drag with the left button |
| whole photo | double-click, or `F` |
| previous / next photo | `←` `→` (or `PageUp` `PageDown`) |
| follow a walrus | click its mask; click it again, beside the walruses or `Esc` to let it go |
| sex-age status of a walrus | right click on it |
| previous / next photo with the chosen walrus | `[` `]` (or the `◀` `▶` buttons next to the walrus list) |
| masks on / off | `M` |
| walrus tracks on / off | `T` |
| select photos in the list | `Ctrl` + click: one more, `Shift` + click: a range, `Ctrl` + `A`: all in the list, `Esc`: none |

The letter keys also work with the Russian keyboard layout.

The overlay at the top of the photo shows the photo name, the walrus count, the zoom, the followed walrus and
its status, and messages such as "no tracks on this photo".

---

## Predict

**Predict** predicts **the photos selected in the list** (`Ctrl` + click, `Shift` + click, `Ctrl` + `A` for
the whole group or day) or, with nothing selected, the photo on screen.

- Selected photos are always predicted again (the program asks first when there are several).
- After the prediction the photos of the day are **split into groups again** and the Group list is updated;
  the tracks of the changed groups are built again when they are next shown.
- A progress bar, the time left and **Stop** are shown while it runs. **Stop** lets the photos already in work
  finish.
- Masks and counts appear as photos get ready; you can browse meanwhile. The browser may even be closed; the
  console window must stay open.
- The computer does not go to sleep while a prediction runs (the screen may still turn off).

The result of each photo is a text file `<day>\Predict\<folder>__<photo>.txt` (see
[Files the program writes](#files-the-program-writes)). An existing file is replaced only when that photo is
predicted again.

---

## Groups: photo series from one point

A group is the series of photos the drone takes **while hanging over one point** (for example 120–180
telephoto frames every 2 s plus a few wide-angle overview frames), before it flies on to the next point. After
every **Predict** the photos of the day are split into such groups:

- **Points** come from the GPS of the photos: hanging, neighbouring photos are a few centimetres apart; flying,
  10–25 m. Small moves of the drone (under 12 m) stay the same point. Photos taken while flying, taking off or
  landing (far below the survey height) are in no group.
- **Within a point** neighbouring photos stay together while their views overlap: by matching the images, or
  where that fails (sand, surf, blur) by matching the predicted walruses. If the camera turns away, a new group
  starts (`G03b`). A pause over 30 s also starts a new group.
- **Only series with walruses** become groups (decided by the predictions, so predict first). Series of empty
  sand, sea or sky do not.
- Groups are named by their point: `G01`, `G02` … in time order. Overview frames (another zoom) taken from the
  point belong to its group; the walrus tracks use the series frames (main zoom) only.

The photos are **not moved**: the groups are saved to `<day>\Groups.json`. Grouping takes about 1 minute per
1000 photos (no graphics card needed). Example: a day of 699 photos → 5 points, 5 groups of 119–178 photos,
7 photos taken while flying.

---

## Walrus tracks and following a walrus

### Walrus tracks (Display → walrus tracks, `T`)

Each walrus gets **its own colour**, the same on every photo of its group: going through the photos you see
the same animal in the same colour. Walruses are tracked only **within a group**, on its series photos. The
overlay says when a photo has no tracks (no groups yet, photo in no group, overview photo of another zoom).
Walruses without a track (seen on one photo only, or low confidence) keep the mask colour.

When the group on screen has no tracks yet, or they are out of date after Predict, they are built by
themselves (a few seconds to about 1 minute per group; the progress bar shows it).

### Walrus list

Right under the walrus tracks switch, shown while it is on: the walruses of the group chosen in the Group list
(of every group of the day when all photos are shown), **the ones seen on most photos first**, for example
`G03  #12 · 140 frames · F 6-9` (group, walrus number, number of photos, sex-age status if given).

A group has thousands of tracks, most of them on 1–2 photos, so the list holds the first 1,000; any other
walrus can be clicked on the photo. Picking a walrus opens a photo with it, zoomed in on it; `◀` `▶` (or `[`
`]`) go to the previous / next photo with it. The photos with it get a dot in the photo list.

### Following a walrus (click on its mask)

Click a walrus mask (with or without walrus tracks): it gets a white outline and is **followed**: going to the
next photos (`←` `→`) the view keeps its zoom and stays centred on that walrus; where it is not on a photo the
view stays where it was. Click it again, click beside the walruses or press `Esc` to let it go.

- With tracks the walrus is followed by its track.
- Without them (a day without groups, or a group whose tracks are being built) it is followed by its place:
  on the next photo, the mask lying where it was (the drone hovers over one point, so a walrus moves little
  from one photo to the next). When the tracks are ready, the following switches to the track.

---

## Sex-age status (right click on a walrus)

The walrus tracks are there so that each walrus can be given its **sex-age status** by hand.

1. **Right click on a walrus.** It gets the white outline (it is followed) and a dialog lists the categories,
   ordered as on the field form *Walrus Age Structure*:

   | Juveniles (age, years) | Adult females | Adult males | Unknown |
   |---|---|---|---|
   | Calf · 1 · 2 · 3 · 4-5 · JUVENILE 1-5 | F 6-9 · F 10-15 · F 15 | M 6-9 · M 10-15 · M 15 | UNK |

2. **Click a category.** It is saved at once. The current status is marked in the dialog; **No status**
   removes it; `Esc` or a click elsewhere closes the dialog.
3. Use **Opacity** (Display) to make the masks faint enough to see the animal well.

The status belongs to **the walrus, not to one photo**: it is shown as a label in the colour of its category
above that walrus **on every photo of its track**, after its number in the walrus list, and in the overlay
together with the counts of the group (`Sex-age in G01: F6-9 3 · M15 1 (4 walruses)`).

A walrus without a track (a day without groups) gets its status on that photo only; when the day is grouped and
its tracks are built, the walrus is found again and the status goes to its whole track.

Walrus numbers change whenever the tracks of a group are built again (after Predict). So every walrus with a
status also keeps a point on up to 13 of its photos, and is found again by those points in the new tracks; the
console reports how many were found again.

The class numbers and names are those of the earlier survey software (`global.r`):

| class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| name | UNK | JUVENILE 1-5 | F 6-9 | F 10-15 | F 15 | M 6-9 | M 10-15 | M 15 | Calf | 1 | 2 | 3 | 4-5 |

Saved in `<day>\Track\SexAge.json` (see [Files the program writes](#files-the-program-writes)). Saving needs the
program started with `WLRS_AERO.bat`; the viewer opened on its own shows the statuses but cannot change them.

---

## To labelling and the labelling program

Where the model's outlines are wrong (missed walruses, a stone taken for a walrus, two animals in one mask), the
frame can be corrected by hand. Corrected frames are a collection of checked outlines, for example to measure
the model or to train a better one (training is not part of this program: send the corrected frames to the
author, ivan@npwc.us, see [Retraining the model](#retraining-the-model-send-your-labelled-frames)).

### To labelling (viewer)

**To labelling**, next to **Predict**, copies the selected photos (or else the photo on screen) **with their
prediction** to the labelling folder `<data folder>\Labeling`. The button shows the result for a few seconds
(details in its tooltip). Nothing is overwritten: a photo that is already there is reported as such. If the
photo already has hand labels from the earlier survey software (`<day>\labels\<folder>__<photo>.txt`), they are
taken as the starting point instead of the prediction (the old files are only read).

### The labelling program

Double-click **`labeling\WLRS_LABEL.bat`**. Like the viewer it opens a console window (keep it open) and a page
in the browser. It works on the data folder chosen last time in the viewer (its `Labeling` folder); another one can
be given: `labeling\WLRS_LABEL.bat E:\other\folder`. The viewer and the labelling program can run at the same time.

**Left panel:**

- **Folder** (top): the labelling folder in use, and the **Folder…** button: the Windows folder dialog, to work in
  another folder. Choose the data folder (the one with `Labeling` in it) or the `Labeling` folder itself. The
  frame open at the moment is saved first. The choice is remembered for the next start of the labelling program
  (in `app\settings.json`); the viewer keeps its own data folder. When a different data folder is chosen in the
  viewer later, the labelling program follows the viewer again.
- **Filter**: all frames / not done / done, with the numbers of frames, done frames and walruses in done frames.
- **Frame list**: icon, photo name, day and group, the number of walruses (or `pred.` while only the prediction
  is there) and `✓` for done frames.
- **Frame**:
  - **Start from prediction ≥** (slider): a frame without labels starts from the predicted walruses at or above
    this confidence. The slider works until the first change on the frame. Masks too big to be a walrus
    (patches of sea, surf, sand, see [Size limit](#size-limit-patches-of-sea-surf-sand)) are left out of the
    start and of the hints; the overlay says how many (`4 too big left out of the prediction`).
  - **Walruses**: the count (with how many were drawn by hand), and whether the labels are saved.
  - **Delete selected (n)**: deletes the selected masks (the same as **Del**).
  - **Opacity** of the masks, the selected ones too (0% = outlines only, so the animal under a mask is seen).
  - **Done: outlines checked** (`D`): marks the frame as fully checked by a person.
  - **Hide / Show hints** (`G`): red dashed outlines are **hints**, predictions that are not among the labels
    and were not deleted: mostly the ones below the **Start from prediction** confidence (possibly missed
    walruses), with their confidence.
  - **Remove frame**: moves the photo and its label files to the Windows Recycle Bin (asks first).

**Correcting the prediction.** A frame starts from the model's prediction: you correct it, and every change is
saved as the frame's labels (`labels\`); the prediction itself (`prelabels\`) is never changed. A deleted
prediction is gone from the photo (no hint), also when the frame is opened again; **Ctrl + Z** brings it back
while the frame is open. Walruses **drawn by hand** are shown in **green**, the ones from the prediction in the
mask colour (yellow); so are the hand labels of the earlier survey software.

| Action | How |
|---|---|
| select a walrus (e.g. to delete it) | **click** on it (cyan) |
| add / remove one more | **Shift + click** |
| select all walruses in an area | **Shift + drag** around the area (their centre must be inside); a straight drag from corner to corner selects the rectangle; they are added to the selection |
| delete the selected | **Del** or the **Delete selected** button |
| select none | **Esc**, or click beside the walruses |
| new walrus | **hold the left button and drag along its outline**; it is drawn when you let go (green); **Esc** while drawing cancels it |
| move a point of the selected walrus (one selected) | drag it |
| add a point | drag from the edge of the selected walrus |
| delete a point | **Alt + click** on it |
| take a red hint as a walrus | **Ctrl + click** on the hint |
| undo / redo | **Ctrl + Z** / **Ctrl + Y** (or **Ctrl + Shift + Z**) |
| zoom / pan / whole frame | wheel / right or middle drag / **F** |
| masks on / off, hints on / off | **M**, **G** |
| frame done | **D** or the **Done** checkbox |
| previous / next frame | **←** **→** |

Every change is **saved by itself** (within a second, and when you go to another frame). The left panel can be
made wider by dragging its edge.

### The labelling folder

```
<data folder>\Labeling\
  images\<day>__<folder>__<photo>.JPG     copies of the photos
  prelabels\<day>__<folder>__<photo>.txt  the prediction at the time of copying (the starting point)
  labels\<day>__<folder>__<photo>.txt     the corrected walruses (YOLO-seg, class 0, no confidence)
  state.json                              per frame: marked done, and when; which labels were drawn by
                                          hand ("hand": line numbers); deleted predictions ("deleted": boxes)
  .thumbs\                                icons of the frame list
```

The label files have the same format as the predictions (see below), without the confidence. The survey day
folders are only read by the labelling program.

---

## Files the program writes

All of them are inside the data folder, next to the photos:

```
<data folder>\
  20250916T2138AK_UA\                    a day
    05\S1004851.JPG ...                  your photos (never changed)
    thumbs\05\S1004851.JPG ...           photo icons (made when missing; also read directly from thumbs\)
    Predict\05__S1004851.txt ...         predictions, one file per photo
    Groups.json                          the groups of the day
    Track\G01.json ...                   walrus tracks of each group
    Track\SexAge.json                    sex-age statuses (when given)
  Labeling\                              the labelling folder (when To labelling was used)
```

### `Predict\<folder>__<photo>.txt`

YOLO segmentation format, one line per walrus:

```
0 x1 y1 x2 y2 ... xn yn conf
```

`0` is the class (walrus); the outline points are fractions of the photo width and height (0..1); the last
number is the confidence (0..1). Walruses down to confidence 0.35 are saved; the viewer shows ≥ 0.5 by
default (Confidence slider). A photo without walruses gets an empty file, so it counts as predicted.

Masks that are too big are kept in the file too; the viewer, the groups and the tracks leave them out when they
read it ([Size limit](#size-limit-patches-of-sea-surf-sand)), so the files never have to be predicted again for it.

### `Groups.json`

- `frames`: photos relative to the day, in time order; `group`: the group of each photo (`""` = none);
- `point`, `focal`, `walruses` (confident walruses per photo);
- `groups`: one entry per group (`name, n, first, last, point, focal, series, overview, walruses, start, end,
  lat, lon, alt`);
- `links`: how each photo is tied to the one before (`image` / `masks` / `none`), and the parameters used.

### `Track\<group>.json`

- `frames`: the photo names of the group in order;
- `ndet`: the number of lines in each Predict file (to notice a Predict file that changed);
- `ids`: for every photo, the track id of each line of its Predict file (`0` = no track);
- `tracks`: `[id, number of photos, first, last]`, longest first;
- `motion`: the camera shift between neighbouring photos; `W`, `H`: the photo size;
- `params`: the settings used, among them `size_max` (the size limit). Tracks without `size_max` were built
  before the size limit existed: the viewer treats them as out of date and builds them again (the sex-age
  statuses follow).

(`Track\05.json` and similar files named after a photo folder come from an older version and are not used.)

### `Track\SexAge.json`

```json
{"version": 1,
 "categories": ["UNK", "JUVENILE 1-5", "F 6-9", "..."],
 "walruses": [{"id": 1, "group": "G01", "track": 132, "cls": 3, "cat": "F 10-15",
               "at": {"S1004571": [0.51234, 0.45678], "...": [0, 0]},
               "time": "2026-12-08T19:30:05"}]}
```

- `categories`: the category names; the class number of a category is its position (table above);
- `walruses`: one entry per walrus with a status. `id`: the entry's own number (kept); `group`, `track`: the
  walrus's current track in `Track\<group>.json` (`track` is `0` on a day without groups); `cls`, `cat`: class
  number and name; `at`: a point inside the walrus (fractions of the photo width and height) on up to 13 of its
  photos, used to find it again when the tracks are built anew; `time`: when the status was given.

---

## Model and method

`models\walrus_seg.onnx` is a **preliminary** YOLO26s-seg segmentation model (one class, walrus), trained for 34
epochs on the hand-labelled walruses of **a single survey photo** (flight 20250920T1610). On other days the
light, the blur and the size of the walruses differ, and the model is less sure there (see below). For a better
model, see [Retraining the model](#retraining-the-model-send-your-labelled-frames).

Prediction of a photo (e.g. 8000 × 6000 px):

1. **Fine pass.** The photo is cut into tiles of 1536 px overlapping by 512 px (48 tiles); each tile is resized
   to 640 px, so the walruses are about the size the model was trained on.
2. **No spilling masks, no straight cuts.** Inside a tile the masks compete pixel by pixel: a pixel belongs to
   the walrus whose mask is strongest there. A mask may also reach 10% beyond its box (a box that is too small
   no longer cuts the walrus straight); the competition keeps it off the neighbours.
3. **Tile seams.** A walrus cut by a tile border is taken from the tile that sees it whole; duplicates from
   neighbouring tiles are merged.
4. **Coarse pass.** The same with 2× bigger tiles (3072 px, 12 tiles). It finds walruses the fine pass misses on
   blurred photos and on days where the walruses look bigger (up to 2× more confident walruses on such days).
   A coarse walrus is added only where the fine pass has none, so the masks stay the precise fine ones. Only
   confident coarse walruses (≥ 0.5) no bigger than 3× the median walrus of the photo are added: on days where
   the walruses look small the big tiles otherwise take patches of sand or surf for big walruses.
5. **No overlaps.** Where two final masks still overlap, the area goes to the more confident one.

Checked on a hand-labelled frame (`20250920T1610AK_UA/08/S1008562`, 672 walruses): 670 found, 3 extra,
2 missed, mean mask IoU 0.92, no overlaps.

On days far from the training flight (low sun, gravel) many low-confidence spots are stones and shadows:
move the Confidence slider up there. Correcting frames of such days in the labelling program is the way to
collect material for a better model.

**Tracks** (`app\track_aero.py`, an improved version of the earlier `05_TRACK_BODY_YOLO.r`): the camera moves
between photos (usually 10–30 px, sometimes 300–2000 px), so the shift and rotation between two photos is
estimated from the walruses themselves and the tracks are moved with it; then each walrus is matched to the
next photo by mask overlap (IoU ≥ 0.3). A track may start on any photo (walruses coming into view) and survives
up to 2 photos without a match. New tracks start only from walruses with confidence ≥ 0.5.

### Size limit (patches of sea, surf, sand)

The model sometimes outlines a whole patch of sea, surf, wet sand, tundra or sky as one walrus, often with a
high confidence, so the Confidence slider does not remove them. They are far bigger than any walrus. The
reference is the **large walruses of the same photo**: the 90th percentile of the areas of its walruses with
confidence ≥ 0.5. A mask more than **2.5×** that is not counted as a walrus. A photo with fewer than 10 such
walruses has no size limit. Because the reference comes from the photo itself, the limit works at every height
and zoom.

How it was chosen, on 960 photos of 8 survey days: real walruses, even the biggest lone males close to the
camera, are at most about 2× the reference (one case at 3×), while the patches are 2.2–7× (up to 100× the
median walrus). The limit removes 0.1% of the confident masks, about one per photo, and none on the
hand-labelled frame (its biggest walrus is 1.6× the reference). Comparing with the median walrus instead does
not work: on some days many small spots pull the median down, and real big walruses reach 6–10× it.

The limit is applied when the Predict files are read (the files keep everything):

- **viewer**: the **Size** slider in Display (default 2.5×, off at the right end), for the masks, the counts and
  the clicks;
- **walrus tracks** (`track_aero.py`) and **groups** (`group_aero.py`, walruses per photo): always 2.5×
  (`SIZE_MAX` in `track_aero.py`); a mask over it gets no track;
- the sex-age status points are taken from the same masks;
- **labelling program**: the masks over 2.5× are neither a starting walrus nor a hint (the file in `prelabels\`
  keeps them, as the Predict file; hand labels are never filtered).

### Retraining the model: send your labelled frames

The model was trained on one photo only, and this program does not train models. If the model needs retraining
for your surveys (other places, seasons, light, cameras or flight heights), **write to the author at
[ivan@npwc.us](mailto:ivan@npwc.us)** and send your labelled data:

1. In the viewer, send frames typical of your surveys to labelling (**To labelling**). Frames of different days,
   light, ground and walrus density are worth more than many frames of one day.
2. Correct them in the labelling program: delete the false walruses, draw the missed ones, fix wrong outlines.
   Mark every fully checked frame **Done** (`D`).
3. Send the whole labelling folder `<data folder>\Labeling` (photos in `images\`, outlines in `labels\`,
   `state.json`) as one ZIP file, for example as a link to a cloud folder (the photos are large).

A retrained model is the two files `models\walrus_seg.onnx` and `models\walrus_seg.json`: put them in place of
the old ones.

---

## Speed

One photo alone takes about 5 s on the processor and 2.5–3 s with a graphics card (the network part drops from
about 2.3 s to 0.4 s; the masks and outlines of a photo are made on one processor core). So **several photos
are predicted at once** in separate processes: one per 4 processor threads, at most 6, as many as the free
memory (about 1 GB each) and graphics memory (about 0.4 GB each) allow. The viewer shows
`Compute: … · 6 frames at once` while it runs. The results are identical to predicting one photo at a time.

Measured on a 24-core laptop with an RTX 5080: 0.7–0.9 s per photo with the graphics card (6 at once), 2.8 s
with the processor only; an archive of about 7,800 photos takes 1.5–2 hours instead of about 11.

If a process runs out of memory or crashes, the rest goes on with fewer processes. `--workers N` (or the
environment variable `WLRS_WORKERS=N`) sets the number by hand.

---

## Command line

After the first start the program's Python can be used directly (from the `WLRS_AERO` folder). Every script
lists its options with `--help`.

```
python\python.exe app\predict_aero.py D:\WLRS\CompositionSurveys --days 20250916T2138AK_UA --limit 5
python\python.exe app\group_aero.py D:\WLRS\CompositionSurveys\20250916T2138AK_UA --tracks
python\python.exe app\track_aero.py D:\WLRS\CompositionSurveys\20250916T2138AK_UA --groups G01 G02
```

`predict_aero.py ROOT` options:

| option | meaning |
|---|---|
| `--days DAY ...` | only these day folders (default: all) |
| `--redo` | predict again even if the `.txt` exists (default: skip predicted photos) |
| `--limit N` | only the first N photos per day (for a test) |
| `--out NAME` | output subfolder inside each day (default `Predict`) |
| `--conf 0.35` | lowest confidence saved |
| `--device auto\|gpu\|cpu` | graphics card choice (also `WLRS_DEVICE`, also for the viewer) |
| `--workers N` | photos predicted at once (default: automatic; also `WLRS_WORKERS`) |
| `--threads N` | processor threads (default: all) |
| `--coarse 2` | coarse pass tile factor (0 = fine pass only) |
| `--tile`, `--overlap` | fine pass tile size and overlap in pixels (default from `walrus_seg.json`: 1536, 512) |
| `--mask-thr 0.7`, `--iou 0.7`, `--merge-iom 0.6`, `--max-det 1000` | mask threshold, box NMS inside a tile, duplicate threshold between tiles, max walruses per tile |
| `--no-conf` | do not append the confidence to each line |
| `--model PATH` | another ONNX model (default `models\walrus_seg.onnx`) |

`group_aero.py DAY ... [--tracks]` splits days into groups (`--tracks`: also builds the tracks);
`track_aero.py DAY ... [--groups G01 ...]` builds the tracks of a day's groups.

The servers can be started by hand too (they normally run through the `.bat` files):

```
python\python.exe app\wlrs_server.py [DATA FOLDER] [--port 8770] [--no-browser]
python\python.exe labeling\label_server.py [DATA FOLDER] [--port 8770] [--no-browser]
```

---

## The viewer without the server

`app\viewer.html` can also be opened on its own in Chrome or Edge (double-click it, then **Open survey
folder…**). It then shows photos, existing predictions, groups, tracks and sex-age statuses, and makes missing
icons for the session, but it cannot predict, build tracks, save icons or statuses, or copy to labelling. Use it
to look at a survey on a computer where the program is not installed.

---

## Troubleshooting

**The console window shows "Folder not found".** The data folder does not exist (e.g. the default
`D:\WLRS\CompositionSurveys` on a new computer). Start once with your folder: open a command prompt in the
program folder and run `WLRS_AERO.bat E:\path\to\surveys` (or drag the survey folder onto `WLRS_AERO.bat`).
After that choose folders in the viewer.

**The first start page says the installation failed.** Check the internet connection (or proxy) and click
**Try again**. If the packages install but do not load, install the Microsoft Visual C++ Redistributable (x64,
`https://aka.ms/vs/17/release/vc_redist.x64.exe`) and try again.

**`Model not found`.** `models\walrus_seg.onnx` is missing: download the repository again (a Git client
without LFS is fine: the model is a normal file).

**Prediction uses the processor although there is a graphics card.** Hover over `Compute: CPU (…)` under
Predict to see why (the card was slower, gave different results, or failed). Update the graphics driver, plug
in a laptop, or force it with `WLRS_DEVICE=gpu`. A folder installed before Dec 2026 needs its `python` folder
deleted once (see [Graphics card](#graphics-card-gpu-or-processor-cpu)).

**The browser did not open.** Open the address shown in the console window (`http://127.0.0.1:8770/` or the
next port) by hand.

**"Choose data folder…" shows no dialog.** The Windows folder dialog is shown by Windows PowerShell, which
every Windows has; if it does not appear in front, look for it in the taskbar. The console window shows the
reason when it fails.

**No walrus tracks on a photo.** The day has no groups yet (predict it), the photo is in no group (taken while
flying), or it is an overview photo of another zoom. The overlay says which.

**A sex-age status cannot be saved.** The viewer was opened on its own (`viewer.html`), not through
`WLRS_AERO.bat`.

**The labelling program shows an empty list.** No frame has been sent yet: in the viewer, open a photo and click
**To labelling**. Check that both programs use the same data folder (shown in the console windows).

**Many low-confidence spots on stones or shadows.** Raise the Confidence slider (Display).

**Big patches of sea, surf, sand or tundra outlined as walruses.** Check that the **Size** slider (Display) is
not off; 2.5× hides them. A smaller value (2×) hides more, but may also hide the biggest real walruses.

---

## For developers

- **No build step.** The pages are single HTML files with plain JavaScript; the servers use the Python
  standard library (`http.server`) plus numpy, OpenCV and ONNX Runtime.
- **Start:** `WLRS_AERO.bat` → `app\launcher.ps1` (Windows PowerShell 5.1) → `python\python.exe
  app\wlrs_server.py`. `labeling\WLRS_LABEL.bat` passes `-Server labeling\label_server.py` (a path relative to
  the program folder) to the same launcher. While `python\` is missing or broken, the launcher itself serves
  the first start page and runs `app\setup_python.ps1`, then hands the port over to the server.
- **The embedded Python** does not put the script's folder on `sys.path`; every entry script inserts its own
  folder (and `labeling\` / `app\` where it imports from the other one).
- **Servers** listen on `127.0.0.1` only and refuse POST requests from other origins.
- **`.bat` files must stay ASCII-only** (cmd misreads UTF-8 text in batch files).
- **Hidden features.** Some older controls are not in the viewer for now (the "Individual walrus" panel with
  "Build tracks", the separate Frame / Selected / Group / Day / All days predict buttons, "Find groups"). Their
  code and server endpoints are kept in `viewer.html` (`#later`) and `wlrs_server.py`.
- **Model files:** `models\walrus_seg.onnx` (ONNX, input 640 × 640) and `models\walrus_seg.json` (classes, tile
  size and overlap, training input size). A different ONNX model of the same kind (Ultralytics YOLO-seg export,
  one class) can be used with `--model` or by replacing these two files.

# -*- coding: utf-8 -*-
"""
s01_extract_region_timeseries.py
Reduces each downloaded participant to 379 region time series. Run after each download batch.
For every zip in DOWNLOAD_DIR: check the .md5, extract the small CARIT files (physio, PsychoPy, EV) to
data/AABC_R2/raw, reduce the preprocessed CARIT run to 379 regions (% signal change) with motion, delete the zip.
Output: derivatives/fmri_region_cache/<SUB>.npz (log: derivatives/qc/batch_extract_log.csv)
"""

# %% Settings
import sys
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
except NameError:
    sys.path.insert(0, str(Path.cwd().parent))
import hashlib
import shutil
import tempfile
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import nibabel as nib
import aabc_common as ac

DOWNLOAD_DIR = ac.ROOT / "data"          # where Aspera puts the zips
DELETE_ZIPS = True                       # delete each zip after successful extraction
DELETE_EXISTING_BRAIN_FILES = False      # pilot: delete already-unzipped large CARIT brain files after reducing
TEMP_DIR = Path(tempfile.gettempdir()) / "aabc_tmp"   # local disk, faster than the network drive

ac.REGION_CACHE.mkdir(parents=True, exist_ok=True)
ac.RAW.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
LOG = ac.ROOT / "derivatives" / "qc" / "batch_extract_log.csv"
LOG.parent.mkdir(parents=True, exist_ok=True)
atlas_img = nib.load(ac.ATLAS)

KEEP_PREPROC = ["Movement_Regressors.txt", "Movement_RelativeRMS_mean.txt", "Movement_AbsoluteRMS_mean.txt"]


def md5_ok(z):
    f = z.with_name(z.name + ".md5")
    if not f.exists():
        return None
    h = hashlib.md5()
    with open(z, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == f.read_text().split()[0].strip().lower()


def save_cache(sub, Yr, names, mot_file, rms_file):
    motion = np.loadtxt(mot_file)[: Yr.shape[0]]
    mean_fd = float(np.loadtxt(rms_file)) if rms_file is not None and Path(rms_file).exists() else np.nan
    np.savez_compressed(ac.REGION_CACHE / f"{sub}.npz", Y=Yr, names=np.array(names),
                        motion=motion - motion.mean(0), mean_fd=mean_fd)


def extract_unproc(z):
    n = 0
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            mm = m.replace("\\", "/")
            if f"/unprocessed/{ac.TASK}/" not in mm or mm.endswith("/"):
                continue
            if "/LINKED_DATA/" in mm or mm.endswith(f"{ac.TASK}.json"):
                zf.extract(m, ac.RAW)
                n += 1
    return f"{n} small CARIT files kept"


def extract_preproc(z, sub):
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist() if f"/MNINonLinear/Results/{ac.TASK}/" in m.replace("\\", "/")]
        dts = [m for m in members if m.endswith(ac.DTSERIES)]
        if not dts:
            return "no CARIT brain file in zip"
        small = [m for m in members if Path(m).name in KEEP_PREPROC or "/EVs/" in m.replace("\\", "/")]
        for m in small:
            if not m.endswith("/"):
                zf.extract(m, ac.RAW)
        tmp = TEMP_DIR / sub
        tmp.mkdir(exist_ok=True)
        zf.extract(dts[0], tmp)
        mean = [m for m in members if m.endswith(ac.MEANFILE)]
        if mean:
            zf.extract(mean[0], tmp)
    res_dir = ac.RAW / Path(dts[0]).parent
    Yr, names = ac.reduce_to_regions(tmp / dts[0], (tmp / mean[0]) if mean else None, atlas_img)
    save_cache(sub, Yr, names, res_dir / "Movement_Regressors.txt", res_dir / "Movement_RelativeRMS_mean.txt")
    shutil.rmtree(tmp, ignore_errors=True)
    return f"reduced to {Yr.shape[0]} x {Yr.shape[1]} region time series"


# %% 1) Zips from the latest download
log_rows = []
zips = sorted(DOWNLOAD_DIR.glob("*.zip"))
print(f"{len(zips)} zip files in {DOWNLOAD_DIR}")
for i, z in enumerate(zips, 1):
    sub = z.stem.split("_V1_MR")[0] + "_V1_MR" if "_V1_MR" in z.stem else z.stem.rsplit("_", 1)[0]
    kind = "unproc" if "UnprocTfmri" in z.name else ("preproc" if "TaskFmriRecommended" in z.name else "other")
    print(f"[{i}/{len(zips)}] {z.name}", end=" ... ")
    row = {"time": datetime.now().isoformat(timespec="seconds"), "zip": z.name, "subject": sub, "kind": kind}
    try:
        ok = md5_ok(z)
        row["md5"] = {True: "ok", False: "MISMATCH", None: "no md5 file"}[ok]
        if ok is False:
            row["status"] = "md5 mismatch: download again"
        elif kind == "unproc":
            row["status"] = extract_unproc(z)
        elif kind == "preproc":
            row["status"] = extract_preproc(z, sub)
        else:
            row["status"] = "skipped (not a CARIT package)"
        done = ok is not False and kind in ("unproc", "preproc") and not row["status"].startswith("no CARIT")
        if done and DELETE_ZIPS:
            z.unlink()
            z.with_name(z.name + ".md5").unlink(missing_ok=True)
            row["zip_deleted"] = True
    except Exception as e:
        row["status"] = f"ERROR: {str(e)[:150]}"
    print(row["status"])
    log_rows.append(row)

# %% 2) Already-unzipped CARIT brain files in raw (e.g. the pilot)
for dts_file in sorted(ac.RAW.rglob(ac.DTSERIES)):
    res_dir = dts_file.parent
    sub = res_dir.parents[2].name
    if (ac.REGION_CACHE / f"{sub}.npz").exists():
        status = "already in cache"
    else:
        Yr, names = ac.reduce_to_regions(dts_file, res_dir / ac.MEANFILE, atlas_img)
        save_cache(sub, Yr, names, res_dir / "Movement_Regressors.txt", res_dir / "Movement_RelativeRMS_mean.txt")
        status = f"reduced from raw ({Yr.shape[0]} x {Yr.shape[1]})"
    if DELETE_EXISTING_BRAIN_FILES:
        for big in list(res_dir.glob("*.nii*")):
            big.unlink()
        status += "; large brain files deleted"
    print(f"{sub}: {status}")
    log_rows.append({"time": datetime.now().isoformat(timespec="seconds"), "zip": "", "subject": sub,
                     "kind": "existing raw", "status": status})

# %% 3) Log and summary
log = pd.DataFrame(log_rows)
if len(log):
    log.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
n_cache = len(list(ac.REGION_CACHE.glob("*.npz")))
n_phys = len(list(ac.RAW.rglob(f"{ac.TASK}/LINKED_DATA/PHYSIO/Physio_combined_*.csv")))
size_gb = sum(f.stat().st_size for f in ac.ROOT.rglob("*") if f.is_file()) / 1e9
print(f"\nParticipants with region cache: {n_cache}; with CARIT physio file: {n_phys}")
print(f"Project folder size now: {size_gb:.1f} GB")
errors = log[log["status"].str.contains("error|mismatch|no CARIT", case=False, regex=True)] if len(log) else log
if len(errors):
    print("\nCHECK THESE:")
    print(errors[["zip", "subject", "status"]].to_string(index=False))
print("\nNext: run s02_physio_qc_trials.py")

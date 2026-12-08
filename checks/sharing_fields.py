#!/usr/bin/env python3
"""Check: the `sharing` degree of every crop (Diyi, Dec 8 2026). Five values, one per way a contributed dataset may be used or shown:
public, shareable, pre-training-only, hold-until-paper, not-asked. The key sits next to `license` on the crop's root `zarr.json` and on `raw/zarr.json`.

Findings:
  sharing_invalid   error    a value that is not an object, a status outside the five, an unknown key, a bad `until`, or a hold without an `until`
  sharing_mismatch  error    the root and the raw disagree on the status
  sharing_expired   warning  a hold whose `until` date has passed: ask the contributor again and update the record
  sharing_missing   warning  no `sharing` key (every older crop): it counts as `not-asked`, so it is NOT free to show or release; set it when the contributor answers

A missing key is a warning, not an error, because the collection was not backfilled (about 840 crops): the default meaning is "treat as not shareable". The board field and the
repository label are compared with this metadata by a separate, GitHub-reading check (not here: this check reads files only).
"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.report import write_check_report
from common.vocab import NON_DATASET_DIRS
from common.zarr_meta import group_exists, read_group_attrs

CHECK_NAME = "sharing_fields"
STATUSES = ("public", "shareable", "pre-training-only", "hold-until-paper", "not-asked")
KEYS = {"status", "until", "contact", "recorded", "issue"}


def problems(b) -> list[str]:
    if not isinstance(b, dict):
        return ["sharing is not an object"]
    out = []
    if b.get("status") not in STATUSES:
        out.append(f"status {b.get('status')!r} is not one of {', '.join(STATUSES)}")
    if set(b) - KEYS:
        out.append(f"unknown keys {sorted(set(b) - KEYS)}")
    if b.get("until") not in (None, "") and not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", str(b["until"])):
        out.append(f"until {b['until']!r} is not YYYY-MM or YYYY-MM-DD")
    if b.get("status") == "hold-until-paper" and not b.get("until"):
        out.append("a hold needs an `until` (the latest date it is expected to end)")
    return out


def _expired(b, today: datetime.date) -> bool:
    if not isinstance(b, dict) or b.get("status") != "hold-until-paper" or not b.get("until"):
        return False
    m = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", str(b["until"]))
    if not m:
        return False
    y, mo, d = int(m.group(1)), int(m.group(2)), m.group(3)
    if d is None:                                                    # a month: it ends with that month
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        return today >= datetime.date(y, mo, 1)
    try:
        return today > datetime.date(y, mo, int(d))
    except ValueError:
        return False


def _finding(rel, dataset, field, actual, expected, severity, fix):
    return {"check": CHECK_NAME, "dataset": dataset, "path": rel, "field": field, "actual": actual, "expected": expected, "severity": severity, "suggested_fix": fix}


def check_crop(crop_dir: Path, root: Path, dataset: str, today: datetime.date | None = None) -> list[dict]:
    today = today or datetime.date.today()
    findings, seen = [], {}
    for label, d in (("root", crop_dir), ("raw", crop_dir / "raw")):
        if not group_exists(d):
            continue
        attrs = read_group_attrs(d)
        if attrs is None:
            continue
        rel = str(d.relative_to(root))
        if "sharing" not in attrs:
            findings.append(_finding(rel, dataset, "sharing_missing", "missing", "a `sharing` object next to `license`", "warning",
                                     "none needed: it counts as `not-asked`; set the degree when the contributor answers (tools/patch_sharing.py)"))
            continue
        b = attrs["sharing"]
        bad = problems(b)
        if bad:
            findings.append(_finding(rel, dataset, "sharing_invalid", "; ".join(bad), "a valid sharing object", "error", "fix the `sharing` object of this file"))
            continue
        seen[label] = b["status"]
        if _expired(b, today):
            findings.append(_finding(rel, dataset, "sharing_expired", f"hold until {b['until']} has passed", "a current degree", "warning",
                                     "ask the contributor whether the paper is out, then update the record, the metadata, the label and the board field"))
    if len(set(seen.values())) > 1:
        findings.append(_finding(str(crop_dir.relative_to(root)), dataset, "sharing_mismatch", f"root {seen.get('root')} vs raw {seen.get('raw')}", "the same status on root and raw",
                                 "error", "set the same degree on both files (tools/patch_sharing.py)"))
    return findings


def iter_crop_dirs(root: Path):
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in NON_DATASET_DIRS):
        for crop_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir() and p.name.endswith(".zarr")):
            yield dataset_dir.name, crop_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data", help="Directory to scan (default: data)")
    parser.add_argument("--reports-dir", default="reports", help="Where to write dated reports (default: reports)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")
    findings, n_crops = [], 0
    for dataset_name, crop_dir in iter_crop_dirs(root):
        n_crops += 1
        findings.extend(check_crop(crop_dir, root, dataset_name))
    write_check_report(CHECK_NAME, findings, reports_dir=Path(args.reports_dir), date=datetime.date.today().isoformat())
    by = {}
    for f in findings:
        by[f["field"]] = by.get(f["field"], 0) + 1
    print(f"{CHECK_NAME}: {len(findings)} finding(s) across {n_crops} crop(s) under {root}: {by}")
    if any(f["severity"] == "error" for f in findings):
        sys.exit(1)


if __name__ == "__main__":
    main()

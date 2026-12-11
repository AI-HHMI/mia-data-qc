#!/usr/bin/env python3
"""Check: the `sharing` block of a crop (simplified Dec 11 2026, Jakob's 1-1). A crop is marked only when its dataset is KNOWN not shareable for publication; the block is
{"contact", "email" (optional), "issue"} and sits next to `license` on the crop's root `zarr.json` and on `raw/zarr.json`. A crop without the key is normal (it is not marked).

Findings:
  sharing_invalid   error    not an object, a key other than contact, email, issue (the old five degrees: status, until, recorded), no contact, a bad email, or an issue that is not `owner/repo#N`
  sharing_mismatch  error    only one of root and raw has the block, or they differ

The repository label `Sharing: NO` on the issues is compared with this metadata by a separate, GitHub-reading check (not here: this check reads files only).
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
KEYS = {"contact", "email", "issue"}
_ISSUE = re.compile(r"[\w.-]+/[\w.-]+#\d+")


def problems(b) -> list[str]:
    if not isinstance(b, dict):
        return ["sharing is not an object"]
    out = []
    if set(b) - KEYS:
        out.append(f"unknown keys {sorted(set(b) - KEYS)} (only contact, email, issue)")
    if not str(b.get("contact") or "").strip():
        out.append("a contact is needed")
    if b.get("email") not in (None, "") and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", str(b["email"])):
        out.append(f"email {b['email']!r} is not an address")
    if not _ISSUE.fullmatch(str(b.get("issue") or "")):
        out.append(f"issue {b.get('issue')!r} is not `owner/repo#N`")
    return out


def _finding(rel, dataset, field, actual, expected, severity, fix):
    return {"check": CHECK_NAME, "dataset": dataset, "path": rel, "field": field, "actual": actual, "expected": expected, "severity": severity, "suggested_fix": fix}


def check_crop(crop_dir: Path, root: Path, dataset: str, today: datetime.date | None = None) -> list[dict]:
    findings, seen = [], {}
    for label, d in (("root", crop_dir), ("raw", crop_dir / "raw")):
        if not group_exists(d):
            continue
        attrs = read_group_attrs(d)
        if attrs is None:
            continue
        rel = str(d.relative_to(root))
        seen[label] = attrs.get("sharing")
        if "sharing" not in attrs:
            continue
        bad = problems(attrs["sharing"])
        if bad:
            findings.append(_finding(rel, dataset, "sharing_invalid", "; ".join(bad), "{contact, email, issue}", "error", "rewrite the `sharing` object of this file (tools/patch_sharing.py)"))
    if len(seen) == 2 and seen["root"] != seen["raw"]:
        findings.append(_finding(str(crop_dir.relative_to(root)), dataset, "sharing_mismatch", f"root {seen['root']} vs raw {seen['raw']}", "the same block on root and raw", "error",
                                 "set the same block on both files (tools/patch_sharing.py)"))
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

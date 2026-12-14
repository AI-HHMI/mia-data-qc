#!/usr/bin/env python3
"""Check: every coarser pyramid level sits where the finest level (s0) says the data is.

For every zarr.json / .zattrs with an OME multiscales block (crop root, raw/, each label) that has two or more levels, each level l > 0 must carry the
translation   T0 + (scale_l - scale_0) / 2   on every spatial axis: the position of s0 plus the half-voxel shift of the downsampling. A writer that
puts the crop's position on s0 only and leaves the coarser levels with just the half-voxel shift (TensorSwitch 2.0.2/2.0.3, found Dec 11 2026 by Emin Orhan
on all 198 stores of em-drosophila-flyem-cns-mito-gt-v6: s1 = 4 instead of 151556) makes every coarser level unreadable in place; no earlier check saw it, because
`pyramid_consistency` compares level NAMES with the disk and `label_grid_offset` looks at s0 only.

Findings: `level_translation_wrong` (a level has a translation that is not the expected one) and `level_translation_missing` (s0 has a position or the downsampling
a half-voxel shift, and the level carries no translation at all). Tolerance: 1e-3 of the s0 voxel. Zarr v2 and v3 groups are both read.
"""
import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.report import write_check_report
from common.zarr_meta import get_multiscale, read_group_attrs

try:
    from checks.pyramid_consistency import iter_groups
except ImportError:                                           # run as a script from inside checks/
    from pyramid_consistency import iter_groups

CHECK_NAME = "pyramid_level_translations"
TOL = 1e-3


def _spatial_idx(ms, n):
    axes = ms.get("axes") or []
    idx = [i for i, a in enumerate(axes) if (a.get("type") if isinstance(a, dict) else None) == "space"]
    return idx if idx else list(range(n))


def _st(ds):
    scale = trans = None
    for t in ds.get("coordinateTransformations") or []:
        if t.get("type") == "scale":
            scale = t.get("scale")
        elif t.get("type") == "translation":
            trans = t.get("translation")
    return scale, trans


def check_group(group_dir: Path, root: Path, dataset: str) -> list[dict]:
    ms = get_multiscale(read_group_attrs(group_dir))
    if ms is None:
        return []
    ds = ms.get("datasets") or []
    if len(ds) < 2:
        return []
    sc0, t0 = _st(ds[0])
    if not sc0:
        return []
    sp = _spatial_idx(ms, len(sc0))
    t0 = [t0[i] if t0 else 0.0 for i in range(len(sc0))]
    out = []
    rel = str(group_dir.relative_to(root))
    for d in ds[1:]:
        sc, tr = _st(d)
        if not sc or len(sc) != len(sc0):
            continue
        want = [t0[i] + (sc[i] - sc0[i]) / 2.0 for i in range(len(sc0))]
        if tr is None:
            if any(abs(want[i]) > TOL * sc0[i] for i in sp):
                out.append({"check": CHECK_NAME, "dataset": dataset, "path": rel, "field": "level_translation_missing", "level": d.get("path"),
                            "actual": None, "expected": [want[i] for i in sp],
                            "suggested_fix": "add the translation s0 translation + (scale_l - scale_0) / 2 to this level (tools: Jakob/scripts/lmvd/fix_pyramid_level_translations.py)"})
            continue
        if any(abs(tr[i] - want[i]) > TOL * sc0[i] for i in sp):
            out.append({"check": CHECK_NAME, "dataset": dataset, "path": rel, "field": "level_translation_wrong", "level": d.get("path"),
                        "actual": [tr[i] for i in sp], "expected": [want[i] for i in sp],
                        "suggested_fix": "set this level's translation to s0 translation + (scale_l - scale_0) / 2 (tools: Jakob/scripts/lmvd/fix_pyramid_level_translations.py)"})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", help="Directory to scan (default: data)")
    parser.add_argument("--reports-dir", default="reports", help="Where to write dated reports (default: reports)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")
    findings, n = [], 0
    for dataset_name, group_dir, _orph, _prefix in iter_groups(root):
        n += 1
        findings.extend(check_group(group_dir, root, dataset_name))
    write_check_report(CHECK_NAME, findings, reports_dir=Path(args.reports_dir), date=datetime.date.today().isoformat())
    print(f"{CHECK_NAME}: {len(findings)} finding(s) across {n} group(s) under {root}")
    if findings:
        sys.exit(1)


if __name__ == "__main__":
    main()

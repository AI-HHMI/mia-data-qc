#!/usr/bin/env python3
"""Check: cross-reference every real label on disk against every
`mia_annotation` issue at a terminal ingested status
(`manual_gt_ingested`/`public_gt_ingested`/`proofread_ingested`/`auto_pred_ingested`),
in both directions, using the 3-component title convention
(`{dataset-dir}_{crop}_{label-name}`) as an exact-string index built directly
from real on-disk names -- not a board path field (those can be stale; see
`label_field_drift.py`'s own docstring for why this check uses title instead
of `source_Image_Path`, which turned out to resolve every case that
`source_Image_Path`-based matching previously missed).

Six distinct outcomes, flagged separately so each can be handled differently:
- `untracked_label` (error): a real label with no issue at all referencing it,
  at any status.
- `issue_status_lag` (warning): a real label whose title exact-matches a
  real issue, but that issue isn't at a terminal/ingested status yet (e.g.
  still "Proofreading") even though the data already exists on disk -- the
  work is tracked, just not closed out. See Dec 7 2026 below.
- `snapshot_tracked_by_umbrella` (warning): an informal/interim label under a
  dataset whose whole round is hand-confirmed tracked by one freeform-titled
  issue (`UMBRELLA_ISSUE_REGISTRY`), named by issue number -- disappears on
  its own once that issue reaches a terminal status. See Dec 7 2026 below.
- `untracked_snapshot` (warning): a real label matching an informal-snapshot
  naming pattern -- `{...}snap(shot)?_MMDDYYYY` at the end of the name, an
  optional model/tool token (e.g. `LSD`, `cellpose`) and either spelling of
  snap(shot) both allowed, generalized Oct 21 2026 so a future model name
  doesn't need its own regex, plus an optional trailing `_halfX`/`_bboxN`
  split-export suffix (`_halfA`/`_halfB` found Dec 7 2026, `_bbox1`/`_bbox2`/
  `_bbox3` found Dec 12 2026 -- a crop annotated as multiple separate boxes
  each gets its own weekly snapshot) -- with no dedicated issue. Likely intentional
  (only the current/final snapshot in a weekly export series, or a one-off
  "let me look at progress" export of an in-progress pipeline, gets tracked),
  lower urgency, flagged for visibility only. The same bucket also catches
  an inter-annotator `_assessment_{name}` label (two or more independent
  small assessments on one crop, by design never individually tracked --
  the umbrella issue stays at a pre-ingest board status since it's an
  assessment pass, not full annotation).
- `title_format_mismatch` (error): a terminal-status issue whose title uses
  the old slash-separated format (`dataset/crop/label`) instead of the
  current underscore-joined 3-component convention -- the issue does track a
  real label, it just needs a rename, not new tracking.
- `issue_no_matching_label` (error): a terminal-status issue whose title (in
  the current convention) doesn't correspond to any real directory on disk
  at all -- likely renamed or removed without updating/closing the issue.
  Category-tracker issues (one per label type on a >100-crop dataset, title
  has no `crop-NNN` token at all) are excluded from this -- they're not
  supposed to resolve to a single label.

Real corpus survey (Oct 9 2026): 1158 real labels, 1124 mia_annotation
items (1104 at a terminal status). 61 real labels have no matching terminal
issue title: 46 are superseded-snapshot history (expected), 15 are
genuinely untracked (2 known-pending inter-annotator assessments on
`exm-drosophila-rubinlab-30X_lobeTm1_...`, the Betzig `crop-010`
auto_pred-cell label the corpus owner flagged directly, and several Thayer
pipeline-intermediate labels). 7 terminal issues don't match the canonical
index: 5 are category trackers (correctly excluded), 2 are the known
slash-titled Thayer t10/t25 issues (title_format_mismatch) -- these 2 are
deliberately not also counted as `untracked_label` on the real-label side,
since they're tracked, just under the wrong title format.

Oct 21 2026: resolved real findings from the Oct 9 survey -- the 3 slash-
titled Thayer t10/t25/t40 issues renamed to the 3-component convention
(title_format_mismatch 0); generalized `_SNAPSHOT_RE` beyond the single
`-snap_MMDDYYYY` spelling (it missed `exm-mouse-liconn-*`'s
`_LSD_snapshot_MMDDYYYY` labels -- a different pipeline's own informal
one-off-export convention, not previously recognized) and added
`_ASSESSMENT_RE` for the `exm-drosophila-rubinlab-30X_lobeTm1_...`
inter-annotator `_assessment_{name}` pair -- both moved from `untracked_label`
(error) to `untracked_snapshot` (informational warning), matching documented
team intent in both cases, not a real tracking gap. Also reused
`label_naming.py`'s `legacy_naming: true` metadata field (not a new
mechanism) for the same 10 `example_annotations_Thayer` pre-convention
labels -- same reasoning, informational not error.

Dec 7 2026: a real misclassification found and fixed -- a label whose title
exact-matches a *real* mia_annotation issue, just one not yet at a terminal
status (e.g. still "Proofreading"), was reported as `untracked_label` with
the literal text "no mia_annotation issue references this label" -- false,
since an issue clearly does (`manual_gt-neuron-final` on
`FlyID49-2ndgel-DUP-BIS-40XW005-20260625`, issue #1138, Status: Proofreading,
even though the `-final`-named label already exists on disk). `terminal_titles`
only ever indexed terminal-status issues, so any exact-title match at a
non-terminal status fell through to the same bucket as a label with no issue
at all. Fixed by also indexing *every* real issue title (any status) and
checking it first: an exact-title, non-terminal match is now
`issue_status_lag` (warning, not error -- the work is tracked, just not
closed out yet) instead of `untracked_label`.

Oct 22 2026: an informal-snapshot/legacy-named label is now excluded
entirely (not even `untracked_snapshot`) if a `-final`-named sibling in the
same crop covers the *same real physical region* (`common.zarr_meta.
spatial_range()`/`ranges_match()`, the same region-comparison already used
by `divergent_voxel_counts.py`) -- genuinely done, not worth a warning at
all. Deliberately region-matched, not just "any final exists in this crop":
a dataset can run two independent rounds at once over two different
regions (e.g. DG/cortex/hippocampus's legacy whole-crop `manual_gt-cell-*`
snapshot series, already closed out by its own whole-crop `-final`, running
alongside a brand new sub-region `auto_pred-cell-LSD_snapshot_*`
prediction/proofreading round with no final yet) -- only the round with a
region-matching final is actually finished.
"""
import argparse
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.github import fetch_project_items, MIA_ANNOTATION_PROJECT
from common.report import write_check_report
from common.vocab import NON_DATASET_DIRS
from common.zarr_meta import group_exists, ranges_match, read_array_meta, read_group_attrs, spatial_range

CHECK_NAME = "label_orphaned_ingest"

TERMINAL_STATUSES = {
    "manual_gt_ingested", "public_gt_ingested", "proofread_ingested", "auto_pred_ingested",
}
# Same dtype rule as label_manifest_consistency.py's Nov 11 2026 exemption: a
# float-typed array under labels/ is a reference image (e.g. a probability
# map before thresholding), never meant to carry its own mia_annotation
# issue -- OME-Zarr label pixels must be integers, so a float array was never
# put in the labels manifest or tracked as a label in the first place. Real
# case confirmed Dec 7 2026: `auto_pred-mitochondria-sam_vit_l_prob`
# (FlyID49-2ndgel-BIS-40XW002) is explicitly documented, not orphaned --
# mia_pretraining#334 explains it's Fengtong Du's pre-threshold SAM ViT-L
# prediction, deliberately kept off the label list (and will never get a
# dedicated issue, confirmed by Diyi) so a probability map listed there
# doesn't break Neuroglancer/Fileglancer's segmentation-layer view.
FLOAT_DTYPES = {"float32", "float64", "<f4", "<f8", ">f4", ">f8"}


def _is_float_label(label_dir: Path) -> bool:
    meta = read_array_meta(label_dir / "s0")
    if meta is None:
        return False
    return meta.get("dtype") in FLOAT_DTYPES
_SNAPSHOT_RE = re.compile(r"[-_](?:[A-Za-z0-9]+_)*snap(?:shot)?_\d{8}(?:_(?P<split>(?:half|bbox)\w*))?$")
_ASSESSMENT_RE = re.compile(r"[-_]assessment_\w+$")
_CROP_TOKEN_RE = re.compile(r"crop-\d{3}")
_FINAL_RE = re.compile(r"(?:-final|_postproofread)$")

# Dec 7 2026: some multi-week proofreading rounds are tracked by one
# freeform-titled "umbrella" issue covering the whole round (e.g. "LICONN
# Cortex - LSD Prediction Proofreading") instead of a title matching this
# check's canonical {dataset}_{crop}_{label} convention -- there's no
# reliable way to derive that link from the issue's own title/body text
# automatically, so this is a small hand-maintained registry instead of a
# guess: add an entry here once a dataset's whole round has been manually
# confirmed tracked by one issue (DG/Hippocampus/Cortex confirmed Dec 7 2026
# while investigating this exact report), and every informal/interim label
# under that dataset is reported as `snapshot_tracked_by_umbrella` (naming
# the real issue number) instead of the blanket "no action needed" -- still
# visible on every report (deliberately not suppressed: Diyi wants to
# periodically reopen the named issue and manually confirm whether the
# round has actually closed out), just no longer misleadingly worded as
# untracked. Every future untracked_snapshot finding should get the same
# one-time investigation, then an entry added here.
#
# Dec 14 2026: some datasets run *two independent* rounds over different
# regions of the same crop at once (e.g. a `_bbox1` round and a separate
# `_bbox2` round), each with its own issue -- one dataset-wide issue number
# can't represent that. A registry value may instead be a dict keyed by the
# label's own split suffix (`_SNAPSHOT_RE`'s `split` group, e.g. "bbox1",
# "bbox2", "halfA") mapping to that specific round's issue number.
UMBRELLA_ISSUE_REGISTRY = {
    "exm-mouse-liconn-DG-20250809_ExPID19-02_2ndGel_C5_Atto488_40XW_002": 33,
    # Half B split off into its own issue #1427 Dec 10 2026 ("this is the
    # issue for half B of #34, created so that each half can be followed on
    # its own") -- #34 keeps half A and any pre-split (no-suffix) label.
    "exm-mouse-liconn-hippocampus-202507013_ExPID10-02_2percentAA_S2_Atto488_40XW_004": {
        None: 34, "halfA": 34, "halfB": 1427,
    },
    "exm-mouse-liconn-cortex-20250822_ExPID09_2ndGel_30percentSucrose-Glycerol_40XW_003": 35,
    "exm-drosophila-flyliconn-FlyID26-20260221_2ndgel_S4_B1_40XW002": 1276,
    "exm-drosophila-flyliconn-FlyID49-mirrorscope-central-20260702": 27,
    # #1141 is box 1 (pre-split, no suffix on its own title yet); #1412/#1428
    # are the separately-tracked bbox2/bbox3 rounds (confirmed via their own
    # ingestion comments, not just title text -- Dec 2026's "one issue, one
    # bbox" reorg announcement's box numbering didn't match the real titles).
    "exm-drosophila-flyliconn-matt-PPS-261015-002-OpticLobe-30x": {
        None: 1141, "bbox1": 1141, "bbox2": 1412, "bbox3": 1428,
    },
    "exm-drosophila-flyliconn-matt-phDye20-Gel12-OpticLobe-32x": 1129,
    "exm-drosophila-rubinlab-Valentina-iSIM-Hari-101626": 31,
    "exm-drosophila-rubinlab-Valentina-multiviewSIM-101926": {"bbox1": 1403, "bbox2": 1429},
    "exm-mouse-liconn-RID19-retina-confocal": {"bbox1": 1413, "bbox2": 1430},
    "exm-drosophila-flyliconn-FlyID69-2ndgel-S9-40XW001-20261024": 1277,
    "exm-drosophila-flyliconn-FlyID49-2ndgel-BIS-40XW002-20260625": 26,
}


def _has_matching_final(label_dir: Path) -> bool:
    """True if a `-final`- or `_postproofread`-named sibling exists in the
    same crop covering the *same real physical region* (not just the same
    crop) -- a dataset can genuinely run two independent rounds over two
    different regions at once (e.g. the legacy whole-crop manual_gt series,
    already closed out by its own `-final`, alongside a brand new sub-region
    prediction/proofreading round with no final yet); only a region-matching
    final means this specific snapshot is truly done, not just "some final
    exists somewhere in this crop." `_postproofread` added Dec 7 2026: the
    Betzig per-timepoint proofreading convention names its own completed
    label `manual_gt-cell-tN_postproofread` instead of `-final` -- found
    while investigating why `proofread-cell-t5_snapshot_11032026` still
    showed as untracked even though issue #1134's own thread documents it
    was superseded by `manual_gt-cell-t5_postproofread` (same 86 ids /
    92,121,516 voxels) weeks ago.
    """
    this_range = spatial_range(label_dir)
    if this_range is None:
        return False
    labels_dir = label_dir.parent
    for sibling in labels_dir.iterdir():
        if sibling == label_dir or not sibling.is_dir() or not _FINAL_RE.search(sibling.name):
            continue
        final_range = spatial_range(sibling)
        if final_range is not None and ranges_match(this_range, final_range):
            return True
    return False


def build_canonical_index(root: Path):
    """{canonical_title: label_dir} for every real label on disk."""
    index = {}
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in NON_DATASET_DIRS):
        for crop_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir() and p.name.endswith(".zarr")):
            labels_dir = crop_dir / "labels"
            if not labels_dir.is_dir():
                continue
            crop_name = crop_dir.name[:-len(".zarr")]
            for label_dir in sorted(p for p in labels_dir.iterdir() if p.is_dir()):
                if group_exists(label_dir):
                    index[f"{dataset_dir.name}_{crop_name}_{label_dir.name}"] = label_dir
    return index


def check_issues(terminal_items: list, canonical: dict, root: Path):
    """Reverse direction: every terminal issue should resolve to a real label."""
    findings = []
    format_mismatch_keys = set()  # (dataset_dir_name, label_name) already reported here

    for item in terminal_items:
        title = item.get("title") or ""
        if title in canonical:
            continue

        url = item.get("content", {}).get("url", "")

        if "/" in title:
            parts = title.split("/")
            format_mismatch_keys.add((parts[0], parts[-1]))
            findings.append({
                "check": CHECK_NAME, "dataset": parts[0], "path": f"mia_annotation issue {url}",
                "field": "title_format_mismatch",
                "actual": title,
                "expected": "the current {dataset-dir}_{crop}_{label-name} title convention",
                "severity": "error",
                "suggested_fix": "rename this issue's title to the current 3-component convention",
            })
            continue

        if not _CROP_TOKEN_RE.search(title):
            continue  # category-tracker issue -- not supposed to resolve to one label

        findings.append({
            "check": CHECK_NAME, "dataset": title.split("_")[0], "path": f"mia_annotation issue {url}",
            "field": "issue_no_matching_label",
            "actual": title,
            "expected": "a real label directory matching this title on disk",
            "severity": "error",
            "suggested_fix": "the dataset/crop/label this issue tracks may have been renamed or removed -- verify and update or close the issue",
        })

    return findings, format_mismatch_keys


def check_labels(canonical: dict, terminal_titles: set, format_mismatch_keys: set, root: Path,
                  all_titles: dict, items_by_number: dict):
    """Forward direction: every real label should have a tracking issue."""
    findings = []
    for title, label_dir in canonical.items():
        if title in terminal_titles:
            continue

        dataset_name = label_dir.parents[2].name
        if (dataset_name, label_dir.name) in format_mismatch_keys:
            continue  # tracked, just under the old title format -- already reported on the issue side
        if _is_float_label(label_dir):
            continue  # a float reference image, never meant to carry its own issue -- see FLOAT_DTYPES above

        rel = str(label_dir.relative_to(root))
        attrs = read_group_attrs(label_dir)
        is_legacy = attrs is not None and attrs.get("legacy_naming")
        snapshot_match = _SNAPSHOT_RE.search(title)
        is_informal = snapshot_match or _ASSESSMENT_RE.search(title) or is_legacy
        if is_informal and _has_matching_final(label_dir):
            continue  # a -final sibling already covers this exact region -- genuinely done, not even worth a warning

        registry_entry = UMBRELLA_ISSUE_REGISTRY.get(dataset_name)
        if isinstance(registry_entry, dict):
            # Two+ independent rounds on this dataset -- resolve by the
            # label's own split suffix (e.g. "bbox1" vs "bbox2"), not the
            # dataset alone.
            split = snapshot_match.group("split") if snapshot_match else None
            umbrella_number = registry_entry.get(split)
        else:
            umbrella_number = registry_entry
        umbrella_item = items_by_number.get(umbrella_number) if umbrella_number else None
        if is_informal and umbrella_item is not None:
            if umbrella_item.get("status") in TERMINAL_STATUSES:
                continue  # the umbrella round itself is now closed out -- this interim label is done, not worth listing
            findings.append({
                "check": CHECK_NAME, "dataset": dataset_name, "path": rel,
                "field": "snapshot_tracked_by_umbrella",
                "actual": f'part of the round tracked by mia_annotation issue #{umbrella_number} '
                          f'(status "{umbrella_item.get("status", "")}")',
                "expected": "resolved automatically once issue #{} reaches a terminal status".format(umbrella_number),
                "severity": "warning",
                "suggested_fix": f"check issue #{umbrella_number} to confirm whether this round has actually closed out",
            })
            continue

        non_terminal = all_titles.get(title)
        if non_terminal is not None:
            if _FINAL_RE.search(label_dir.name):
                # A `-final`/`_postproofread`-named label is self-describing as
                # done -- its own matched issue's current status can lag or get
                # repurposed for a *later* round built on top of this already-
                # finished label (e.g. manual_gt-neuron-final/#1138, still
                # "Proofreading" because a follow-up proofreading pass was
                # opened against it, not because the final itself is unfinished
                # -- Diyi, Dec 7 2026), so it's not worth flagging here.
                continue
            url = non_terminal.get("content", {}).get("url", "")
            status = non_terminal.get("status", "")
            findings.append({
                "check": CHECK_NAME, "dataset": dataset_name, "path": rel,
                "field": "issue_status_lag",
                "actual": f'mia_annotation issue {url} tracks this label but is at status "{status}", not yet terminal',
                "expected": "issue status moved to the matching terminal (*_ingested) status once ingestion is actually complete",
                "severity": "warning",
                "suggested_fix": "if this label's work is genuinely done, update the issue's board status to the matching terminal status; otherwise no action needed yet",
            })
        elif is_informal:
            findings.append({
                "check": CHECK_NAME, "dataset": dataset_name, "path": rel,
                "field": "untracked_snapshot",
                "actual": "no mia_annotation issue references this label",
                "expected": "expected for a superseded snapshot in a weekly-export series (informational)",
                "severity": "warning",
                "suggested_fix": "no action needed unless this snapshot should have its own issue",
            })
        else:
            findings.append({
                "check": CHECK_NAME, "dataset": dataset_name, "path": rel,
                "field": "untracked_label",
                "actual": "no mia_annotation issue references this label",
                "expected": "a mia_annotation issue tracking this label",
                "severity": "error",
                "suggested_fix": "create a mia_annotation issue for this label (not automated -- flag only)",
            })
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", help="Directory to scan (default: data)")
    parser.add_argument("--reports-dir", default="reports", help="Where to write dated reports (default: reports)")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    canonical = build_canonical_index(root)
    items = fetch_project_items(MIA_ANNOTATION_PROJECT["owner"], MIA_ANNOTATION_PROJECT["number"])
    terminal_items = [i for i in items if i.get("status") in TERMINAL_STATUSES]
    terminal_titles = {i.get("title") for i in terminal_items}
    # Every real issue's title, any status -- lets check_labels() tell "no
    # issue at all" (untracked_label) apart from "a real issue exists, just
    # not terminal yet" (issue_status_lag). First-seen wins on a duplicate
    # title (not expected in practice).
    all_titles = {}
    items_by_number = {}
    for i in items:
        t = i.get("title")
        if t and t not in all_titles:
            all_titles[t] = i
        n = i.get("content", {}).get("number")
        if n is not None and n not in items_by_number:
            items_by_number[n] = i

    issue_findings, format_mismatch_keys = check_issues(terminal_items, canonical, root)
    label_findings = check_labels(canonical, terminal_titles, format_mismatch_keys, root, all_titles, items_by_number)
    findings = issue_findings + label_findings

    run_date = datetime.date.today().isoformat()
    write_check_report(CHECK_NAME, findings, reports_dir=Path(args.reports_dir), date=run_date)

    print(f"{CHECK_NAME}: {len(findings)} finding(s) across {len(canonical)} real label(s) "
          f"and {len(terminal_items)} terminal mia_annotation issue(s)")
    if findings:
        sys.exit(1)


if __name__ == "__main__":
    main()

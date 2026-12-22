"""Audit region-to-target IDs without importing GPU/detector dependencies.

Run from the project root: python tools/audit_attack_obj_ids.py
Reports describe the current eval labels/regions and compare legacy matching
with corrected matching. They do not rerun inference or change experiment data.
"""

import argparse
import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
MODELS = {
    "fasterrcnn": (
        "attack_colorfod_mmdetection.py",
        "fasterrcnn_common_valuearea0.85_16_0.3_3+1",
        "fasterrcnn_result_valuearea0.85_16_0.3_3+1_mul3_iter100_ratio0.15",
    ),
    "yolov5lu": (
        "attack_colorfod.py",
        "yolov5lu_common_value0.85_16_0.3_3+1",
        "yolov5lu_result_value0.85_16_0.3_mul3_iter100_ratio0.15",
    ),
}


def load_attack_functions(path):
    """Use the shared production label code without importing detector libraries."""
    from colorfd_attack import data

    entry = importlib.import_module(Path(path).stem)
    return vars(data).copy(), SimpleNamespace(**asdict(entry.AttackConfig()))


def read_logged_totals(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {Path(row[0]).stem: int(row[2])
                for row in csv.reader(handle, skipinitialspace=True)
                if row and row[0].endswith(".jpg")}


def audit_model(model, root=PROJECT_DIR, image_size=800):
    script, region_name, result_name = MODELS[model]
    namespace, cfg = load_attack_functions(root / script)
    current_default_image_size = cfg.image_size
    # These eval images and saved attack outputs are 800x800; the YOLO
    # script currently defaults to a separate 640px simulation dataset.
    cfg.image_size = image_size
    labels_dir = root / "data/plane/eval/labels"
    regions_dir = root / "data/plane/eval/keyregions/common_feature" / model / region_name
    result_dir = root / "results/plane/eval" / model / result_name
    logged = read_logged_totals(result_dir / "asr_results.txt")
    rows = []
    for image in sorted((root / "data/plane/eval/images").glob("*.jpg")):
        labels, ids = namespace["_read_filtered_labels"](labels_dir / (image.stem + ".txt"), cfg)
        groups = namespace["read_fod_areas_grouped_from_txt"](regions_dir / (image.stem + ".txt"))
        raw = [line.split() for line in (labels_dir / (image.stem + ".txt")).read_text(
            encoding="utf-8-sig").splitlines() if line.strip()]
        aircraft_count = sum(int(row[0]) in cfg.target_class for row in raw)
        invalid = sorted(k for k in groups if k < 0 or k >= aircraft_count)
        if invalid:
            raise ValueError(f"{model}/{image.name}: unknown original region IDs {invalid}")
        # Edges are (region's original ID, target's original ID).
        legacy_edges = [(i, obj_id) for i, obj_id in enumerate(ids) if groups.get(i)]
        fixed_edges = [(obj_id, obj_id) for obj_id in ids if groups.get(obj_id)]
        legacy_labels, _ = namespace["apply_external_fod_areas_to_labels"](
            labels, groups, cfg, list(range(len(labels))))
        fixed_labels, _ = namespace["apply_external_fod_areas_to_labels"](labels, groups, cfg, ids)
        if len(legacy_labels) != len(legacy_edges) or len(fixed_labels) != len(fixed_edges):
            raise AssertionError(f"{model}/{image.name}: matching audit disagrees with production code")
        wrong = [(region, target) for region, target in legacy_edges if region != target]
        changed = legacy_edges != fixed_edges
        missing_ids = sorted({region for region, _ in fixed_edges} - {region for region, _ in legacy_edges})
        output_exists = (result_dir / "attack_imgs" /
                         f"{image.stem}-iter100-ratio0.15-mul3_output.png").is_file()
        rows.append({
            "image": image.name,
            "size_filtered_original_ids": ids,
            "region_original_ids": sorted(groups),
            "legacy_region_to_target": legacy_edges,
            "wrong_region_to_target": wrong,
            "previously_unmatched_region_ids": missing_ids,
            "fixed_target_ids": [target for _, target in fixed_edges],
            "regions_excluded_by_size": sorted(set(groups) - set(ids)),
            "legacy_target_count": len(legacy_labels),
            "fixed_target_count": len(fixed_labels),
            "logged_target_count": logged.get(image.stem),
            "legacy_count_agrees_with_log": logged.get(image.stem) == len(legacy_labels),
            "matching_changed": changed,
            "existing_attack_image": output_exists,
        })
    affected = [r["image"] for r in rows if r["matching_changed"]]
    summary = {
        "script": script, "regions_dir": str(regions_dir), "results_dir": str(result_dir),
        "image_count": len(rows),
        "current_script_default_image_size": current_default_image_size,
        "settings": {key: getattr(cfg, key) for key in
                     ("image_size", "target_class", "min_size", "max_size", "patch_ratio")},
        "wrong_target_images": [r["image"] for r in rows if r["wrong_region_to_target"]],
        "previously_unmatched_images": [r["image"] for r in rows if r["previously_unmatched_region_ids"]],
        "affected_images": affected,
        "unaffected_images": len(rows) - len(affected),
        "legacy_targets": sum(r["legacy_target_count"] for r in rows),
        "fixed_targets": sum(r["fixed_target_count"] for r in rows),
        "wrong_region_assignments": sum(len(r["wrong_region_to_target"]) for r in rows),
        "previously_unmatched_region_groups": sum(len(r["previously_unmatched_region_ids"]) for r in rows),
        "log_count_disagreements": [r["image"] for r in rows if not r["legacy_count_agrees_with_log"]],
        "affected_existing_results": [r["image"] for r in rows if r["matching_changed"] and r["existing_attack_image"]],
        "missing_result_images": [r["image"] for r in rows if not r["existing_attack_image"]],
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "reports/attack_obj_id_audit")
    parser.add_argument("--image-size", type=int, default=800,
                        help="Eval label coordinate scale (default: 800, matching eval images/results)")
    args = parser.parse_args()
    # Finish validation for both models before writing any reports.
    audits = {model: audit_model(model, image_size=args.image_size) for model in MODELS}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model, (rows, result) in audits.items():
        with (args.out_dir / f"{model}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items()} for row in rows)
        summary[model] = result
    summary["scope"] = (
        "Reconstructed from current eval labels and region files, using the eval image size "
        "and current attack class/min/max-size filters. Historical run configs were not saved. "
        "Legacy counts are compared with saved ASR logs. No detector inference was rerun."
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

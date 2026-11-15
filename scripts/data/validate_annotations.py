#!/usr/bin/env python3
"""
Annotation Validation Script for Anti-Drone Detection System
Validate annotation quality and consistency.
"""

import argparse
import sys
import json
from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Validate annotations")

    parser.add_argument("--input", type=str, required=True,
                       help="Input directory with annotations")
    parser.add_argument("--format", type=str, required=True,
                       choices=["voc", "coco", "yolo"],
                       help="Annotation format")
    parser.add_argument("--classes", type=str, nargs="+", default=None,
                       help="Expected class names")
    parser.add_argument("--images-dir", type=str, default=None,
                       help="Images directory (for YOLO format validation)")
    parser.add_argument("--check", type=str, nargs="+", default=["all"],
                       choices=["all", "format", "consistency", "bbox", "classes", "missing", "duplicates"],
                       help="Validation checks to run")
    parser.add_argument("--output", type=str, default=None,
                       help="Output report file")
    parser.add_argument("--fix", action="store_true", default=False,
                       help="Attempt to fix minor issues")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def validate_yolo_annotations(input_dir: Path, images_dir: Path, class_names: List[str],
                             checks: List[str]) -> Dict:
    """Validate YOLO format annotations."""
    labels_dir = input_dir if (input_dir / "labels").exists() else input_dir / "labels"

    issues = {
        "format_errors": [],
        "bbox_errors": [],
        "class_errors": [],
        "missing_files": [],
        "empty_files": [],
        "duplicate_entries": [],
        "stats": {
            "total_files": 0,
            "valid_files": 0,
            "total_objects": 0,
            "class_distribution": Counter(),
        }
    }

    if not labels_dir.exists():
        issues["format_errors"].append(f"Labels directory not found: {labels_dir}")
        return issues

    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    label_files = list(labels_dir.rglob("*.txt"))

    for label_path in label_files:
        issues["stats"]["total_files"] += 1

        # Check corresponding image exists
        if images_dir:
            img_found = False
            for ext in image_exts:
                img_path = images_dir / (label_path.stem + ext)
                if img_path.exists():
                    img_found = True
                    break
            if not img_found:
                issues["missing_files"].append({
                    "label": str(label_path),
                    "expected_image": label_path.stem + ".jpg",
                })

        # Parse label file
        try:
            with open(label_path, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]

            if len(lines) == 0:
                issues["empty_files"].append(str(label_path))
                continue

            issues["stats"]["valid_files"] += 1

            seen_boxes = set()
            for line_num, line in enumerate(lines, 1):
                parts = line.split()

                # Format check
                if len(parts) != 5:
                    issues["format_errors"].append({
                        "file": str(label_path),
                        "line": line_num,
                        "content": line,
                        "error": f"Expected 5 values, got {len(parts)}",
                    })
                    continue

                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                except ValueError as e:
                    issues["format_errors"].append({
                        "file": str(label_path),
                        "line": line_num,
                        "content": line,
                        "error": f"Invalid number format: {e}",
                    })
                    continue

                # Class check
                if class_names and class_id >= len(class_names):
                    issues["class_errors"].append({
                        "file": str(label_path),
                        "line": line_num,
                        "class_id": class_id,
                        "max_classes": len(class_names),
                    })
                elif class_names:
                    issues["stats"]["class_distribution"][class_names[class_id]] += 1

                # Bbox validation
                bbox_issues = []
                if not (0 <= x_center <= 1):
                    bbox_issues.append(f"x_center out of range [0,1]: {x_center}")
                if not (0 <= y_center <= 1):
                    bbox_issues.append(f"y_center out of range [0,1]: {y_center}")
                if not (0 < width <= 1):
                    bbox_issues.append(f"width out of range (0,1]: {width}")
                if not (0 < height <= 1):
                    bbox_issues.append(f"height out of range (0,1]: {height}")

                if bbox_issues:
                    issues["bbox_errors"].append({
                        "file": str(label_path),
                        "line": line_num,
                        "bbox": [x_center, y_center, width, height],
                        "issues": bbox_issues,
                    })

                # Duplicate check
                box_key = (class_id, round(x_center, 6), round(y_center, 6), round(width, 6), round(height, 6))
                if box_key in seen_boxes:
                    issues["duplicate_entries"].append({
                        "file": str(label_path),
                        "line": line_num,
                        "bbox": box_key,
                    })
                seen_boxes.add(box_key)

                issues["stats"]["total_objects"] += 1

        except Exception as e:
            issues["format_errors"].append({
                "file": str(label_path),
                "error": f"Failed to parse: {e}",
            })

    return issues


def validate_coco_annotations(ann_path: Path, class_names: List[str],
                             checks: List[str]) -> Dict:
    """Validate COCO format annotations."""
    issues = {
        "format_errors": [],
        "bbox_errors": [],
        "class_errors": [],
        "missing_images": [],
        "duplicate_annotations": [],
        "stats": {
            "total_images": 0,
            "total_annotations": 0,
            "categories": [],
            "class_distribution": Counter(),
        }
    }

    with open(ann_path, 'r') as f:
        coco = json.load(f)

    # Validate structure
    required_keys = ['images', 'annotations', 'categories']
    for key in required_keys:
        if key not in coco:
            issues["format_errors"].append(f"Missing required key: {key}")

    if issues["format_errors"]:
        return issues

    # Build maps
    images = {img['id']: img for img in coco['images']}
    categories = {cat['id']: cat['name'] for cat in coco['categories']}
    issues["stats"]["categories"] = list(categories.values())

    # Check images
    issues["stats"]["total_images"] = len(images)
    for img_id, img in images.items():
        required_fields = ['id', 'file_name', 'width', 'height']
        for field in required_fields:
            if field not in img:
                issues["format_errors"].append({
                    "image_id": img_id,
                    "missing_field": field,
                })

        if img['width'] <= 0 or img['height'] <= 0:
            issues["bbox_errors"].append({
                "image_id": img_id,
                "issue": f"Invalid image dimensions: {img['width']}x{img['height']}",
            })

    # Check annotations
    ann_by_image = {}
    seen_annotations = set()

    for ann in coco['annotations']:
        issues["stats"]["total_annotations"] += 1

        # Required fields
        required_fields = ['id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd']
        for field in required_fields:
            if field not in ann:
                issues["format_errors"].append({
                    "annotation_id": ann.get('id', 'unknown'),
                    "missing_field": field,
                })

        # Image reference
        if ann['image_id'] not in images:
            issues["missing_images"].append({
                "annotation_id": ann['id'],
                "referenced_image_id": ann['image_id'],
            })
        else:
            if ann['image_id'] not in ann_by_image:
                ann_by_image[ann['image_id']] = []
            ann_by_image[ann['image_id']].append(ann)

        # Category
        cat_id = ann['category_id']
        if cat_id not in categories:
            issues["class_errors"].append({
                "annotation_id": ann['id'],
                "category_id": cat_id,
                "available_categories": list(categories.keys()),
            })
        else:
            cat_name = categories[cat_id]
            if class_names and cat_name not in class_names:
                issues["class_errors"].append({
                    "annotation_id": ann['id'],
                    "category_name": cat_name,
                    "expected_classes": class_names,
                })
            else:
                issues["stats"]["class_distribution"][cat_name] += 1

        # Bbox validation
        x, y, w, h = ann['bbox']
        img = images.get(ann['image_id'])

        bbox_issues = []
        if w <= 0 or h <= 0:
            bbox_issues.append(f"Invalid bbox size: {w}x{h}")
        if x < 0 or y < 0:
            bbox_issues.append(f"Negative bbox coordinates: ({x}, {y})")
        if img and (x + w > img['width'] or y + h > img['height']):
            bbox_issues.append(f"Bbox exceeds image bounds: ({x}, {y}, {w}, {h}) vs {img['width']}x{img['height']}")

        if bbox_issues:
            issues["bbox_errors"].append({
                "annotation_id": ann['id'],
                "bbox": [x, y, w, h],
                "issues": bbox_issues,
            })

        # Area check
        if abs(ann['area'] - w * h) > 1:
            issues["bbox_errors"].append({
                "annotation_id": ann['id'],
                "issue": f"Area mismatch: annotated={ann['area']}, calculated={w*h}",
            })

        # Duplicate check
        ann_key = (ann['image_id'], cat_id, round(x, 2), round(y, 2), round(w, 2), round(h, 2))
        if ann_key in seen_annotations:
            issues["duplicate_annotations"].append({
                "annotation_id": ann['id'],
                "duplicate_of": ann_key,
            })
        seen_annotations.add(ann_key)

    return issues


def validate_voc_annotations(input_dir: Path, class_names: List[str],
                            checks: List[str]) -> Dict:
    """Validate VOC format annotations."""
    import xml.etree.ElementTree as ET

    ann_dir = input_dir if input_dir.name == "Annotations" else input_dir / "Annotations"

    issues = {
        "format_errors": [],
        "bbox_errors": [],
        "class_errors": [],
        "missing_files": [],
        "stats": {
            "total_files": 0,
            "valid_files": 0,
            "total_objects": 0,
            "class_distribution": Counter(),
        }
    }

    if not ann_dir.exists():
        issues["format_errors"].append(f"Annotations directory not found: {ann_dir}")
        return issues

    xml_files = list(ann_dir.rglob("*.xml"))

    for xml_path in xml_files:
        issues["stats"]["total_files"] += 1

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Check required elements
            required = ['filename', 'size', 'object']
            for req in required:
                if root.find(req) is None:
                    issues["format_errors"].append({
                        "file": str(xml_path),
                        "missing_element": req,
                    })

            size = root.find('size')
            if size is not None:
                width = int(size.find('width').text) if size.find('width') is not None else 0
                height = int(size.find('height').text) if size.find('height') is not None else 0

                if width <= 0 or height <= 0:
                    issues["bbox_errors"].append({
                        "file": str(xml_path),
                        "issue": f"Invalid image size: {width}x{height}",
                    })

            for obj in root.findall('object'):
                issues["stats"]["total_objects"] += 1

                name = obj.find('name').text if obj.find('name') is not None else None
                if name is None:
                    issues["class_errors"].append({
                        "file": str(xml_path),
                        "issue": "Object missing name",
                    })
                    continue

                if class_names and name not in class_names:
                    issues["class_errors"].append({
                        "file": str(xml_path),
                        "class": name,
                        "expected": class_names,
                    })
                else:
                    issues["stats"]["class_distribution"][name] += 1

                bbox = obj.find('bndbox')
                if bbox is not None:
                    xmin = int(bbox.find('xmin').text) if bbox.find('xmin') is not None else 0
                    ymin = int(bbox.find('ymin').text) if bbox.find('ymin') is not None else 0
                    xmax = int(bbox.find('xmax').text) if bbox.find('xmax') is not None else 0
                    ymax = int(bbox.find('ymax').text) if bbox.find('ymax') is not None else 0

                    bbox_issues = []
                    if xmin >= xmax or ymin >= ymax:
                        bbox_issues.append(f"Invalid bbox coordinates: ({xmin}, {ymin}, {xmax}, {ymax})")
                    if xmin < 0 or ymin < 0:
                        bbox_issues.append(f"Negative coordinates: ({xmin}, {ymin})")
                    if width > 0 and (xmax > width or ymax > height):
                        bbox_issues.append(f"Bbox exceeds image: ({xmin}, {ymin}, {xmax}, {ymax}) vs {width}x{height}")

                    if bbox_issues:
                        issues["bbox_errors"].append({
                            "file": str(xml_path),
                            "object": name,
                            "bbox": [xmin, ymin, xmax, ymax],
                            "issues": bbox_issues,
                        })

            issues["stats"]["valid_files"] += 1

        except ET.ParseError as e:
            issues["format_errors"].append({
                "file": str(xml_path),
                "error": f"XML parse error: {e}",
            })
        except Exception as e:
            issues["format_errors"].append({
                "file": str(xml_path),
                "error": f"Unexpected error: {e}",
            })

    return issues


def print_validation_report(issues: Dict, format: str):
    """Print validation report."""
    print("\n" + "=" * 60)
    print(f"ANNOTATION VALIDATION REPORT ({format.upper()})")
    print("=" * 60)

    stats = issues["stats"]
    print(f"\nStatistics:")
    for key, value in stats.items():
        if isinstance(value, Counter):
            print(f"  {key}:")
            for k, v in value.most_common():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")

    # Issues
    issue_types = [
        ("format_errors", "Format Errors"),
        ("bbox_errors", "Bounding Box Errors"),
        ("class_errors", "Class Errors"),
        ("missing_files", "Missing Files"),
        ("empty_files", "Empty Annotation Files"),
        ("duplicate_entries", "Duplicate Entries"),
        ("duplicate_annotations", "Duplicate Annotations"),
        ("missing_images", "Missing Referenced Images"),
    ]

    total_issues = 0
    for key, title in issue_types:
        items = issues.get(key, [])
        if items:
            total_issues += len(items)
            print(f"\n{title} ({len(items)}):")
            for item in items[:10]:  # Show first 10
                print(f"  - {item}")
            if len(items) > 10:
                print(f"  ... and {len(items) - 10} more")

    print(f"\nTotal Issues: {total_issues}")
    if total_issues == 0:
        print("✅ All validation checks passed!")
    else:
        print("❌ Validation issues found")


def save_report(issues: Dict, output_path: Path):
    """Save validation report to JSON."""
    # Convert Counter to dict
    def convert(obj):
        if isinstance(obj, Counter):
            return dict(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    serializable = convert(issues)
    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    input_path = Path(args.input)

    if not input_path.exists():
        logger.error(f"Input path not found: {input_path}")
        return 1

    images_dir = Path(args.images_dir) if args.images_dir else None

    # Determine checks
    if "all" in args.check:
        checks = ["format", "consistency", "bbox", "classes", "missing", "duplicates"]
    else:
        checks = args.check

    logger.info("=" * 60)
    logger.info(f"Annotation Validation ({args.format.upper()})")
    logger.info("=" * 60)
    logger.info(f"Input: {input_path}")
    logger.info(f"Format: {args.format}")
    logger.info(f"Classes: {args.classes}")
    logger.info(f"Checks: {checks}")

    # Run validation
    if args.format == "yolo":
        issues = validate_yolo_annotations(input_path, images_dir, args.classes, checks)
    elif args.format == "coco":
        # Find annotation file
        ann_files = list(input_path.glob("*.json"))
        if not ann_files:
            ann_files = list(input_path.rglob("*.json"))
        if not ann_files:
            logger.error("No COCO annotation file found")
            return 1
        issues = validate_coco_annotations(ann_files[0], args.classes, checks)
    elif args.format == "voc":
        issues = validate_voc_annotations(input_path, args.classes, checks)

    # Print report
    print_validation_report(issues, args.format)

    # Save report
    if args.output:
        save_report(issues, Path(args.output))
        logger.info(f"Report saved to {args.output}")

    # Exit code based on issues
    total_issues = sum(len(v) for k, v in issues.items() if k != "stats" and isinstance(v, list))
    return 1 if total_issues > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
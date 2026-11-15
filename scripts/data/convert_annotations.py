#!/usr/bin/env python3
"""
Annotation Format Converter for Anti-Drone Detection System
Convert between VOC, COCO, and YOLO annotation formats.
"""

import argparse
import sys
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Convert annotation formats")

    parser.add_argument("--input", type=str, required=True,
                       help="Input directory with annotations")
    parser.add_argument("--output", type=str, required=True,
                       help="Output directory for converted annotations")
    parser.add_argument("--input-format", type=str, required=True,
                       choices=["voc", "coco", "yolo"],
                       help="Input annotation format")
    parser.add_argument("--output-format", type=str, required=True,
                       choices=["voc", "coco", "yolo"],
                       help="Output annotation format")
    parser.add_argument("--classes", type=str, nargs="+", default=None,
                       help="Class names (required for VOC/YOLO)")
    parser.add_argument("--class-map", type=str, default=None,
                       help="JSON file mapping input class names to output class names")
    parser.add_argument("--images-dir", type=str, default=None,
                       help="Images directory (for YOLO format to get image sizes)")
    parser.add_argument("--recursive", action="store_true", default=True,
                       help="Search subdirectories recursively")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def get_image_size(image_path: Path) -> tuple:
    """Get image width and height."""
    import cv2
    img = cv2.imread(str(image_path))
    if img is not None:
        return img.shape[1], img.shape[0]
    return None, None


def parse_voc_annotation(xml_path: Path, class_names: List[str]) -> Dict:
    """Parse VOC XML annotation."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if class_names and name not in class_names:
            continue

        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)

        difficult = int(obj.find('difficult').text) if obj.find('difficult') is not None else 0

        objects.append({
            "class": name,
            "bbox": [xmin, ymin, xmax, ymax],
            "difficult": difficult,
        })

    return {
        "filename": root.find('filename').text,
        "width": width,
        "height": height,
        "objects": objects,
    }


def parse_yolo_annotation(txt_path: Path, class_names: List[str], img_width: int, img_height: int) -> Dict:
    """Parse YOLO format annotation."""
    objects = []

    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            if class_id >= len(class_names):
                continue

            x_center = float(parts[1]) * img_width
            y_center = float(parts[2]) * img_height
            width = float(parts[3]) * img_width
            height = float(parts[4]) * img_height

            xmin = int(x_center - width / 2)
            ymin = int(y_center - height / 2)
            xmax = int(x_center + width / 2)
            ymax = int(y_center + height / 2)

            objects.append({
                "class": class_names[class_id],
                "bbox": [xmin, ymin, xmax, ymax],
            })

    return {
        "filename": txt_path.stem + ".jpg",
        "width": img_width,
        "height": img_height,
        "objects": objects,
    }


def parse_coco_annotation(json_path: Path, class_names: List[str]) -> List[Dict]:
    """Parse COCO format annotation."""
    with open(json_path, 'r') as f:
        coco = json.load(f)

    # Build category map
    cat_map = {cat['id']: cat['name'] for cat in coco['categories']}

    # Build image map
    img_map = {img['id']: img for img in coco['images']}

    # Group annotations by image
    ann_by_img = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in ann_by_img:
            ann_by_img[img_id] = []
        ann_by_img[img_id].append(ann)

    results = []
    for img_id, img_info in img_map.items():
        objects = []
        for ann in ann_by_img.get(img_id, []):
            cat_name = cat_map.get(ann['category_id'], 'unknown')
            if class_names and cat_name not in class_names:
                continue

            x, y, w, h = ann['bbox']
            objects.append({
                "class": cat_name,
                "bbox": [x, y, x + w, y + h],
            })

        results.append({
            "filename": img_info['file_name'],
            "width": img_info['width'],
            "height": img_info['height'],
            "objects": objects,
        })

    return results


def write_voc_annotation(annotation: Dict, output_path: Path, class_names: List[str]):
    """Write VOC XML annotation."""
    root = ET.Element('annotation')

    ET.SubElement(root, 'folder').text = 'images'
    ET.SubElement(root, 'filename').text = annotation['filename']

    size = ET.SubElement(root, 'size')
    ET.SubElement(size, 'width').text = str(annotation['width'])
    ET.SubElement(size, 'height').text = str(annotation['height'])
    ET.SubElement(size, 'depth').text = '3'

    ET.SubElement(root, 'segmented').text = '0'

    for obj in annotation['objects']:
        obj_elem = ET.SubElement(root, 'object')
        ET.SubElement(obj_elem, 'name').text = obj['class']
        ET.SubElement(obj_elem, 'pose').text = 'Unspecified'
        ET.SubElement(obj_elem, 'truncated').text = '0'
        ET.SubElement(obj_elem, 'difficult').text = str(obj.get('difficult', 0))

        bbox = ET.SubElement(obj_elem, 'bndbox')
        ET.SubElement(bbox, 'xmin').text = str(max(0, int(obj['bbox'][0])))
        ET.SubElement(bbox, 'ymin').text = str(max(0, int(obj['bbox'][1])))
        ET.SubElement(bbox, 'xmax').text = str(min(annotation['width'], int(obj['bbox'][2])))
        ET.SubElement(bbox, 'ymax').text = str(min(annotation['height'], int(obj['bbox'][3])))

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding='utf-8', xml_declaration=True)


def write_yolo_annotation(annotation: Dict, output_path: Path, class_names: List[str]):
    """Write YOLO format annotation."""
    with open(output_path, 'w') as f:
        for obj in annotation['objects']:
            if obj['class'] not in class_names:
                continue

            class_id = class_names.index(obj['class'])
            xmin, ymin, xmax, ymax = obj['bbox']

            x_center = (xmin + xmax) / 2 / annotation['width']
            y_center = (ymin + ymax) / 2 / annotation['height']
            width = (xmax - xmin) / annotation['width']
            height = (ymax - ymin) / annotation['height']

            # Clamp to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))

            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def write_coco_annotation(annotations: List[Dict], output_path: Path, class_names: List[str]):
    """Write COCO format annotation."""
    coco = {
        "images": [],
        "annotations": [],
        "categories": [],
    }

    # Categories
    for i, name in enumerate(class_names):
        coco["categories"].append({
            "id": i + 1,
            "name": name,
            "supercategory": "vehicle",
        })

    cat_map = {name: i + 1 for i, name in enumerate(class_names)}

    ann_id = 1
    for img_id, ann in enumerate(annotations, 1):
        coco["images"].append({
            "id": img_id,
            "file_name": ann['filename'],
            "width": ann['width'],
            "height": ann['height'],
        })

        for obj in ann['objects']:
            if obj['class'] not in cat_map:
                continue

            xmin, ymin, xmax, ymax = obj['bbox']
            w = xmax - xmin
            h = ymax - ymin

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_map[obj['class']],
                "bbox": [xmin, ymin, w, h],
                "area": w * h,
                "iscrowd": 0,
            })
            ann_id += 1

    with open(output_path, 'w') as f:
        json.dump(coco, f, indent=2)


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    if args.input_format == args.output_format:
        logger.error("Input and output formats are the same")
        return 1

    # Load class map if provided
    class_map = {}
    if args.class_map:
        with open(args.class_map, 'r') as f:
            class_map = json.load(f)

    # Determine class names
    if args.classes:
        class_names = args.classes
    else:
        # Try to infer from data
        class_names = ["drone"]
        logger.warning("No classes provided, defaulting to ['drone']")

    # Apply class mapping
    if class_map:
        class_names = [class_map.get(c, c) for c in class_names]

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_dir = Path(args.images_dir) if args.images_dir else input_dir

    logger.info("=" * 60)
    logger.info(f"Converting {args.input_format.upper()} -> {args.output_format.upper()}")
    logger.info("=" * 60)
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Classes: {class_names}")

    # Parse input annotations
    annotations = []

    if args.input_format == "voc":
        xml_files = list(input_dir.rglob("*.xml")) if args.recursive else list(input_dir.glob("*.xml"))
        logger.info(f"Found {len(xml_files)} VOC XML files")

        for xml_path in tqdm(xml_files, desc="Parsing VOC"):
            try:
                ann = parse_voc_annotation(xml_path, class_names)
                annotations.append(ann)
            except Exception as e:
                logger.warning(f"Failed to parse {xml_path}: {e}")

    elif args.input_format == "yolo":
        txt_files = list(input_dir.rglob("*.txt")) if args.recursive else list(input_dir.glob("*.txt"))
        logger.info(f"Found {len(txt_files)} YOLO TXT files")

        for txt_path in tqdm(txt_files, desc="Parsing YOLO"):
            # Find corresponding image
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                candidate = images_dir / (txt_path.stem + ext)
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                logger.warning(f"No image found for {txt_path}")
                continue

            width, height = get_image_size(img_path)
            if width is None:
                logger.warning(f"Could not read image {img_path}")
                continue

            try:
                ann = parse_yolo_annotation(txt_path, class_names, width, height)
                annotations.append(ann)
            except Exception as e:
                logger.warning(f"Failed to parse {txt_path}: {e}")

    elif args.input_format == "coco":
        json_files = list(input_dir.rglob("*.json")) if args.recursive else list(input_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} COCO JSON files")

        for json_path in tqdm(json_files, desc="Parsing COCO"):
            try:
                anns = parse_coco_annotation(json_path, class_names)
                annotations.extend(anns)
            except Exception as e:
                logger.warning(f"Failed to parse {json_path}: {e}")

    logger.info(f"Parsed {len(annotations)} annotations")

    # Write output annotations
    if args.output_format == "voc":
        ann_dir = output_dir / "Annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)

        for ann in tqdm(annotations, desc="Writing VOC"):
            out_path = ann_dir / (Path(ann['filename']).stem + ".xml")
            write_voc_annotation(ann, out_path, class_names)

    elif args.output_format == "yolo":
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

        for ann in tqdm(annotations, desc="Writing YOLO"):
            out_path = labels_dir / (Path(ann['filename']).stem + ".txt")
            write_yolo_annotation(ann, out_path, class_names)

    elif args.output_format == "coco":
        out_path = output_dir / "annotations.json"
        write_coco_annotation(annotations, out_path, class_names)

    # Save class names
    classes_path = output_dir / "classes.txt"
    with open(classes_path, 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")

    logger.info(f"Conversion complete! Output saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
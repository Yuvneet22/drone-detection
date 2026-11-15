#!/usr/bin/env python3
"""
INT8 Quantization Script for Anti-Drone Detection System
Post-training quantization to INT8 using ONNX Runtime or PyTorch.
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Optional, List

import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="INT8 quantization")

    parser.add_argument("--model", type=str, required=True,
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to quantize")
    parser.add_argument("--onnx", type=str, required=True,
                       help="Path to ONNX model")
    parser.add_argument("--calib-data", type=str, required=True,
                       help="Calibration data directory (images)")
    parser.add_argument("--output", type=str, required=True,
                       help="Output INT8 ONNX model path")
    parser.add_argument("--method", type=str, default="ort",
                       choices=["ort", "pytorch", "onnxruntime"],
                       help="Quantization method")
    parser.add_argument("--num-calib", type=int, default=100,
                       help="Number of calibration samples")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Input image size")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for calibration")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device")
    parser.add_argument("--per-channel", action="store_true", default=True,
                       help="Per-channel quantization")
    parser.add_argument("--reduce-range", action="store_true", default=False,
                       help="Reduce quantization range")
    parser.add_argument("--validate", action="store_true", default=True,
                       help="Validate quantized model")
    parser.add_argument("--tolerance", type=float, default=1e-2,
                       help="Validation tolerance (higher for INT8)")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    """Get torch device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_calibration_images(calib_dir: Path, num_samples: int, input_size: int) -> List[np.ndarray]:
    """Load calibration images."""
    import cv2

    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    for ext in image_exts:
        image_files.extend(calib_dir.rglob(f"*{ext}"))

    image_files = sorted(image_files)[:num_samples]

    images = []
    for img_path in tqdm(image_files, desc="Loading calibration images"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (input_size, input_size))
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        images.append(img)

    return images


def quantize_with_ort(onnx_path: Path, calib_images: List[np.ndarray],
                     output_path: Path, per_channel: bool = True,
                     reduce_range: bool = False) -> bool:
    """Quantize using ONNX Runtime."""
    try:
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
    except ImportError:
        print("ONNX Runtime quantization not available. Install with: pip install onnxruntime-tools")
        return False

    class CalibrationReader(CalibrationDataReader):
        def __init__(self, images: List[np.ndarray], input_name: str):
            self.images = images
            self.input_name = input_name
            self.index = 0

        def get_next(self):
            if self.index >= len(self.images):
                return None
            img = self.images[self.index]
            self.index += 1
            return {self.input_name: img[np.newaxis, ...].astype(np.float32)}

        def rewind(self):
            self.index = 0

    # Get input name from ONNX model
    import onnx
    model = onnx.load(str(onnx_path))
    input_name = model.graph.input[0].name

    # Create calibration reader
    calib_reader = CalibrationReader(calib_images, input_name)

    # Quantize
    print(f"Quantizing with ONNX Runtime...")
    quantize_static(
        model_input=str(onnx_path),
        model_output=str(output_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )

    print(f"Quantized model saved to {output_path}")
    return True


def quantize_with_pytorch(model_name: str, weights_path: str, calib_images: List[np.ndarray],
                         output_path: Path, device: torch.device, input_size: int) -> bool:
    """Quantize using PyTorch native quantization."""
    try:
        import torch.quantization
    except ImportError:
        print("PyTorch quantization not available")
        return False

    # Load model
    model_type = "yolo" if "yolo" in model_name.lower() else "other"

    config = get_config()
    model_config = config.get_model_config(model_name)
    model_config['device'] = str(device)
    model_config['imgsz'] = input_size

    detector = ModelFactory.create(model_type, model_name, model_config)
    detector.load_model(weights_path)

    if hasattr(detector, 'model'):
        model = detector.model
    else:
        model = detector

    model.eval()
    model.to("cpu")  # Quantization requires CPU

    # Prepare for quantization
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)

    # Calibrate
    print("Calibrating...")
    with torch.no_grad():
        for img in tqdm(calib_images[:50], desc="Calibration"):  # Use subset for speed
            input_tensor = torch.from_numpy(img).unsqueeze(0)
            _ = model(input_tensor)

    # Convert to quantized
    print("Converting to INT8...")
    torch.quantization.convert(model, inplace=True)

    # Save
    torch.jit.save(torch.jit.script(model), str(output_path))

    print(f"Quantized model saved to {output_path}")
    return True


def validate_quantized_model(original_onnx: Path, quantized_onnx: Path,
                           calib_images: List[np.ndarray], tolerance: float) -> bool:
    """Validate quantized model against original."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("ONNX Runtime not available for validation")
        return True

    providers = ['CPUExecutionProvider']

    orig_session = ort.InferenceSession(str(original_onnx), providers=providers)
    quant_session = ort.InferenceSession(str(quantized_onnx), providers=providers)

    orig_input = orig_session.get_inputs()[0].name
    quant_input = quant_session.get_inputs()[0].name

    print("Validating quantized model...")
    max_diffs = []

    for img in tqdm(calib_images[:20], desc="Validation"):
        inp = {orig_input: img[np.newaxis, ...].astype(np.float32)}

        orig_out = orig_session.run(None, inp)
        quant_out = quant_session.run(None, {quant_input: inp[orig_input]})

        for o, q in zip(orig_out, quant_out):
            diff = np.abs(o - q)
            max_diffs.append(np.max(diff))

    max_diffs = np.array(max_diffs)
    print(f"Max difference: {np.max(max_diffs):.6f}")
    print(f"Mean difference: {np.mean(max_diffs):.6f}")
    print(f"P95 difference: {np.percentile(max_diffs, 95):.6f}")

    if np.max(max_diffs) > tolerance:
        print(f"⚠️  Warning: Max difference exceeds tolerance ({tolerance})")
        return False

    print("✅ Validation passed")
    return True


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    device = get_device(args.device)

    logger.info("=" * 60)
    logger.info("INT8 Quantization")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model}")
    logger.info(f"ONNX: {args.onnx}")
    logger.info(f"Calibration data: {args.calib_data}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Method: {args.method}")
    logger.info(f"Calibration samples: {args.num_calib}")

    onnx_path = Path(args.onnx)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not onnx_path.exists():
        logger.error(f"ONNX model not found: {onnx_path}")
        return 1

    calib_dir = Path(args.calib_data)
    if not calib_dir.exists():
        logger.error(f"Calibration data directory not found: {calib_dir}")
        return 1

    # Load calibration images
    logger.info("Loading calibration images...")
    calib_images = get_calibration_images(calib_dir, args.num_calib, args.input_size)
    logger.info(f"Loaded {len(calib_images)} calibration images")

    if len(calib_images) == 0:
        logger.error("No valid calibration images found!")
        return 1

    # Quantize
    success = False

    if args.method in ["ort", "onnxruntime"]:
        success = quantize_with_ort(
            onnx_path, calib_images, output_path,
            per_channel=args.per_channel,
            reduce_range=args.reduce_range,
        )
    elif args.method == "pytorch":
        success = quantize_with_pytorch(
            args.model, args.onnx, calib_images, output_path, device, args.input_size
        )

    if not success:
        logger.error("Quantization failed!")
        return 1

    logger.info(f"Quantization complete: {output_path}")

    # Validate
    if args.validate:
        logger.info("Validating quantized model...")
        validate_quantized_model(onnx_path, output_path, calib_images, args.tolerance)

    # Print file sizes
    orig_size = onnx_path.stat().st_size / (1024 * 1024)
    quant_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Original model: {orig_size:.1f} MB")
    logger.info(f"Quantized model: {quant_size:.1f} MB")
    logger.info(f"Size reduction: {(1 - quant_size/orig_size)*100:.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
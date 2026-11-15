#!/usr/bin/env python3
"""
Model Export Script for Anti-Drone Detection System
Export models to ONNX, TorchScript, TensorRT, and other formats.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export detection models to various formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Export YOLO to ONNX (FP32)
  python export_onnx.py --model yolo11n --weights models/yolo/weights/best.pt --format onnx

  # Export YOLO to ONNX (FP16)
  python export_onnx.py --model yolo11n --weights models/yolo/weights/best.pt --format onnx --half

  # Export to TensorRT engine (requires TensorRT)
  python export_onnx.py --model yolo11n --weights models/yolo/weights/best.pt --format engine --half

  # Export Faster R-CNN to TorchScript
  python export_onnx.py --model faster_rcnn_r50 --weights models/faster_rcnn/weights/best.pth --format torchscript

  # Export with custom input size
  python export_onnx.py --model yolo11n --weights best.pt --format onnx --imgsz 1280

  # Simplify ONNX model
  python export_onnx.py --model yolo11n --weights best.pt --format onnx --simplify
"""
    )

    # Model
    parser.add_argument("--model", type=str, required=True,
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to export")
    parser.add_argument("--weights", type=str, required=True,
                       help="Path to model weights")

    # Export format
    parser.add_argument("--format", type=str, default="onnx",
                       choices=["onnx", "torchscript", "engine", "coreml", "tflite", "saved_model"],
                       help="Export format")

    # Output
    parser.add_argument("--output", type=str, default=None,
                       help="Output file path (auto-generated if not specified)")

    # Model config
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Input image size (square)")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for export")
    parser.add_argument("--half", action="store_true", default=False,
                       help="Export in FP16 (half precision)")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device for export")

    # ONNX specific
    parser.add_argument("--simplify", action="store_true", default=False,
                       help="Simplify ONNX model (requires onnxsim)")
    parser.add_argument("--opset", type=int, default=17,
                       help="ONNX opset version")
    parser.add_argument("--dynamic", action="store_true", default=False,
                       help="Dynamic batch size")
    parser.add_argument("--dynamic-shapes", action="store_true", default=False,
                       help="Dynamic input shapes (H, W)")

    # TensorRT specific
    parser.add_argument("--workspace", type=int, default=4,
                       help="TensorRT workspace size (GB)")
    parser.add_argument("--int8", action="store_true", default=False,
                       help="Build INT8 engine (requires calibration)")
    parser.add_argument("--calib-data", type=str, default=None,
                       help="Calibration data directory for INT8")

    # Validation
    parser.add_argument("--validate", action="store_true", default=True,
                       help="Validate exported model")
    parser.add_argument("--val-data", type=str, default=None,
                       help="Validation data directory")
    parser.add_argument("--tolerance", type=float, default=1e-3,
                       help="Numerical tolerance for validation")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", type=str, default=None)

    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    """Get torch device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def determine_model_type(model_name: str) -> str:
    """Determine model type from name."""
    name = model_name.lower()
    if name.startswith("yolo"):
        return "yolo"
    elif name.startswith("faster_rcnn"):
        return "faster_rcnn"
    elif name.startswith("ssd"):
        return "ssd"
    elif name.startswith("retinanet"):
        return "retinanet"
    return "yolo"


def load_model(model_type: str, model_name: str, weights_path: str, device: torch.device, imgsz: int):
    """Load model with weights."""
    config = get_config()
    model_config = config.get_model_config(model_name)
    model_config['device'] = str(device)
    model_config['imgsz'] = imgsz

    detector = ModelFactory.create(model_type, model_name, model_config)
    detector.load_model(weights_path)

    # Get the underlying model
    if hasattr(detector, 'model'):
        model = detector.model
    else:
        model = detector

    model.eval()
    model.to(device)

    return model, detector


def create_dummy_input(batch_size: int, imgsz: int, device: torch.device) -> torch.Tensor:
    """Create dummy input tensor."""
    return torch.randn(batch_size, 3, imgsz, imgsz, device=device)


def export_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    opset: int = 17,
    simplify: bool = False,
    dynamic_batch: bool = False,
    dynamic_shapes: bool = False,
    half: bool = False,
) -> bool:
    """Export model to ONNX format."""
    try:
        import onnx
        from onnxsim import simplify as onnx_simplify
    except ImportError:
        print("ONNX or onnxsim not installed. Install with: pip install onnx onnxsim")
        return False

    # Dynamic axes
    dynamic_axes = {}
    if dynamic_batch:
        dynamic_axes['input'] = {0: 'batch'}
        dynamic_axes['output'] = {0: 'batch'}
    if dynamic_shapes:
        if 'input' not in dynamic_axes:
            dynamic_axes['input'] = {}
        dynamic_axes['input'][2] = 'height'
        dynamic_axes['input'][3] = 'width'
        if 'output' not in dynamic_axes:
            dynamic_axes['output'] = {}
        dynamic_axes['output'][2] = 'height'
        dynamic_axes['output'][3] = 'width'

    # Export
    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes if dynamic_axes else None,
        verbose=False,
    )

    # Verify
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("ONNX model verified")

    # Simplify
    if simplify:
        print("Simplifying ONNX model...")
        onnx_model_simp, check = onnx_simplify(onnx_model)
        if check:
            onnx.save(onnx_model_simp, str(output_path))
            print("Model simplified successfully")
        else:
            print("Warning: Simplification check failed, keeping original")

    # Half precision
    if half:
        print("Converting to FP16...")
        from onnxconverter_common import float16
        onnx_model_fp16 = float16.convert_float_to_float16(onnx_model)
        onnx.save(onnx_model_fp16, str(output_path))
        print("FP16 conversion complete")

    return True


def export_torchscript(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
) -> bool:
    """Export model to TorchScript."""
    try:
        print(f"Exporting to TorchScript: {output_path}")

        # Trace the model
        traced_model = torch.jit.trace(model, dummy_input)

        # Save
        traced_model.save(str(output_path))
        print("TorchScript model saved")

        # Verify
        loaded = torch.jit.load(str(output_path))
        with torch.no_grad():
            out1 = model(dummy_input)
            out2 = loaded(dummy_input)
            if isinstance(out1, (list, tuple)):
                for o1, o2 in zip(out1, out2):
                    if not torch.allclose(o1, o2, atol=1e-4):
                        print("Warning: Traced model output differs from original")
            elif not torch.allclose(out1, out2, atol=1e-4):
                print("Warning: Traced model output differs from original")

        return True
    except Exception as e:
        print(f"TorchScript export failed: {e}")
        return False


def export_tensorrt(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    half: bool = False,
    workspace_gb: int = 4,
    int8: bool = False,
    calib_data: Optional[str] = None,
) -> bool:
    """Export model to TensorRT engine."""
    try:
        import tensorrt as trt
        from torch2trt import torch2trt
    except ImportError:
        print("TensorRT or torch2trt not installed")
        print("Install tensorrt from NVIDIA and torch2trt from github")
        return False

    print(f"Exporting to TensorRT engine: {output_path}")

    # Convert to FP16 if requested
    if half:
        model = model.half()
        dummy_input = dummy_input.half()

    # Build engine
    model_trt = torch2trt(
        model,
        [dummy_input],
        fp16_mode=half,
        max_workspace_size=workspace_gb << 30,
        int8_mode=int8,
        int8_calib_dataset=calib_data,
    )

    # Save engine
    torch.save(model_trt.state_dict(), str(output_path))
    print("TensorRT engine saved")

    return True


def export_coreml(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
) -> bool:
    """Export model to CoreML."""
    try:
        import coremltools as ct
    except ImportError:
        print("coremltools not installed. Install with: pip install coremltools")
        return False

    print(f"Exporting to CoreML: {output_path}")

    # Trace model
    traced_model = torch.jit.trace(model, dummy_input)

    # Convert
    mlmodel = ct.convert(
        traced_model,
        inputs=[ct.TensorType(name="input", shape=dummy_input.shape)],
        compute_precision=ct.precision.FLOAT16,
    )

    mlmodel.save(str(output_path))
    print("CoreML model saved")

    return True


def validate_export(
    original_model: torch.nn.Module,
    exported_path: Path,
    export_format: str,
    dummy_input: torch.Tensor,
    tolerance: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> bool:
    """Validate exported model against original."""
    print(f"Validating {export_format} export...")

    original_model.eval()
    original_model.to(device)

    with torch.no_grad():
        original_output = original_model(dummy_input)

    if export_format == "onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(str(exported_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        ort_output = session.run(None, {input_name: dummy_input.cpu().numpy()})

        # Compare
        if isinstance(original_output, (list, tuple)):
            for i, (orig, ort_out) in enumerate(zip(original_output, ort_output)):
                diff = np.max(np.abs(orig.cpu().numpy() - ort_out))
                print(f"  Output {i}: max diff = {diff:.6f}")
                if diff > tolerance:
                    print(f"  WARNING: Output {i} exceeds tolerance ({tolerance})")
                    return False
        else:
            diff = np.max(np.abs(original_output.cpu().numpy() - ort_output[0]))
            print(f"  Max diff = {diff:.6f}")
            if diff > tolerance:
                print(f"  WARNING: Exceeds tolerance ({tolerance})")
                return False

    elif export_format == "torchscript":
        loaded = torch.jit.load(str(exported_path), map_location=device)
        loaded.eval()
        with torch.no_grad():
            exported_output = loaded(dummy_input)

        if isinstance(original_output, (list, tuple)):
            for i, (orig, exp) in enumerate(zip(original_output, exported_output)):
                diff = torch.max(torch.abs(orig - exp)).item()
                print(f"  Output {i}: max diff = {diff:.6f}")
                if diff > tolerance:
                    return False
        else:
            diff = torch.max(torch.abs(original_output - exported_output)).item()
            print(f"  Max diff = {diff:.6f}")
            if diff > tolerance:
                return False

    print("Validation PASSED")
    return True


def main():
    args = parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file, level=args.log_level)
    logger = get_logger(__name__)

    # Device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Model type
    model_type = determine_model_type(args.model)

    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        suffix_map = {
            "onnx": ".onnx",
            "torchscript": ".pt",
            "engine": ".engine",
            "coreml": ".mlmodel",
            "tflite": ".tflite",
            "saved_model": "",
        }
        suffix = suffix_map.get(args.format, f".{args.format}")
        output_path = Path(f"models/{model_type}/weights/{args.model}{suffix}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"Model Export: {model_type}/{args.model} -> {args.format.upper()}")
    logger.info("=" * 60)
    logger.info(f"Weights: {args.weights}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Input size: {args.imgsz}x{args.imgsz}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Half precision: {args.half}")

    # Load model
    model, detector = load_model(model_type, args.model, args.weights, device, args.imgsz)

    # Create dummy input
    dummy_input = create_dummy_input(args.batch_size, args.imgsz, device)
    if args.half:
        dummy_input = dummy_input.half()
        model = model.half()

    # Warmup
    print("Warming up...")
    with torch.no_grad():
        for _ in range(3):
            _ = model(dummy_input)

    # Export based on format
    success = False

    if args.format == "onnx":
        success = export_onnx(
            model, dummy_input, output_path,
            opset=args.opset,
            simplify=args.simplify,
            dynamic_batch=args.dynamic,
            dynamic_shapes=args.dynamic_shapes,
            half=args.half,
        )

    elif args.format == "torchscript":
        success = export_torchscript(model, dummy_input, output_path)

    elif args.format == "engine":
        success = export_tensorrt(
            model, dummy_input, output_path,
            half=args.half,
            workspace_gb=args.workspace,
            int8=args.int8,
            calib_data=args.calib_data,
        )

    elif args.format == "coreml":
        success = export_coreml(model, dummy_input, output_path)

    else:
        logger.error(f"Export format '{args.format}' not yet implemented")
        return 1

    if not success:
        logger.error("Export failed")
        return 1

    logger.info(f"Export successful: {output_path}")

    # Validate
    if args.validate:
        if not validate_export(model, output_path, args.format, dummy_input, args.tolerance, device):
            logger.warning("Validation failed - export may have issues")

    # Print file info
    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"Exported model size: {size_mb:.1f} MB")

    return 0


if __name__ == "__main__":
    sys.exit(main())
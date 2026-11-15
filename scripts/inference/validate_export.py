#!/usr/bin/env python3
"""
Export Validation Script for Anti-Drone Detection System
Validate numerical equivalence between original and exported models.
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from typing import Dict, Any

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Validate model export")

    parser.add_argument("--original", type=str, required=True,
                       help="Path to original model weights")
    parser.add_argument("--exported", type=str, required=True,
                       help="Path to exported model (ONNX, TorchScript, etc.)")
    parser.add_argument("--model", type=str, required=True,
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model type")
    parser.add_argument("--data", type=str, default=None,
                       help="Path to validation images directory")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Input image size")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size")
    parser.add_argument("--tolerance", type=float, default=1e-3,
                       help="Numerical tolerance for comparison")
    parser.add_argument("--num-samples", type=int, default=100,
                       help="Number of samples to test")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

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


def load_original_model(model_name: str, weights_path: str, device: torch.device, input_size: int):
    """Load original PyTorch model."""
    model_type = determine_model_type(model_name)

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
    model.to(device)

    return model


def load_exported_model(exported_path: Path, device: torch.device):
    """Load exported model based on format."""
    suffix = exported_path.suffix.lower()

    if suffix == ".onnx":
        import onnxruntime as ort
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device.type == "cuda" else ['CPUExecutionProvider']
        session = ort.InferenceSession(str(exported_path), providers=providers)
        return {"type": "onnx", "session": session}

    elif suffix in [".pt", ".pth", ".torchscript"]:
        model = torch.jit.load(str(exported_path), map_location=device)
        model.eval()
        return {"type": "torchscript", "model": model}

    elif suffix == ".engine":
        # TensorRT engine - would need tensorrt Python API
        raise NotImplementedError("TensorRT engine validation not implemented")

    else:
        raise ValueError(f"Unknown export format: {suffix}")


def run_original_inference(model, dummy_input: torch.Tensor) -> Any:
    """Run inference on original model."""
    with torch.no_grad():
        output = model(dummy_input)

    # Normalize output format
    if isinstance(output, (list, tuple)):
        return [o.cpu().numpy() for o in output]
    elif isinstance(output, dict):
        return {k: v.cpu().numpy() for k, v in output.items()}
    else:
        return output.cpu().numpy()


def run_exported_inference(exported_model: Dict, dummy_input: torch.Tensor) -> Any:
    """Run inference on exported model."""
    model_type = exported_model["type"]

    if model_type == "onnx":
        session = exported_model["session"]
        input_name = session.get_inputs()[0].name
        ort_inputs = {input_name: dummy_input.cpu().numpy()}
        outputs = session.run(None, ort_inputs)
        return outputs

    elif model_type == "torchscript":
        model = exported_model["model"]
        with torch.no_grad():
            output = model(dummy_input)
        if isinstance(output, (list, tuple)):
            return [o.cpu().numpy() for o in output]
        elif isinstance(output, dict):
            return {k: v.cpu().numpy() for k, v in output.items()}
        else:
            return [output.cpu().numpy()]

    raise ValueError(f"Unknown exported model type: {model_type}")


def compare_outputs(original_output: Any, exported_output: Any, tolerance: float) -> Dict:
    """Compare original and exported model outputs."""
    results = {
        "passed": True,
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "details": [],
    }

    # Handle different output structures
    if isinstance(original_output, list) and isinstance(exported_output, list):
        for i, (orig, exp) in enumerate(zip(original_output, exported_output)):
            diff = np.abs(orig - exp)
            max_diff = float(np.max(diff))
            mean_diff = float(np.mean(diff))

            results["details"].append({
                "output_index": i,
                "shape": orig.shape,
                "max_diff": max_diff,
                "mean_diff": mean_diff,
                "passed": max_diff <= tolerance,
            })

            results["max_diff"] = max(results["max_diff"], max_diff)
            results["mean_diff"] = max(results["mean_diff"], mean_diff)

            if max_diff > tolerance:
                results["passed"] = False

    elif isinstance(original_output, dict) and isinstance(exported_output, list):
        # Match by order
        orig_values = list(original_output.values())
        for i, (orig, exp) in enumerate(zip(orig_values, exported_output)):
            diff = np.abs(orig - exp)
            max_diff = float(np.max(diff))
            mean_diff = float(np.mean(diff))

            results["details"].append({
                "output_key": list(original_output.keys())[i],
                "shape": orig.shape,
                "max_diff": max_diff,
                "mean_diff": mean_diff,
                "passed": max_diff <= tolerance,
            })

            results["max_diff"] = max(results["max_diff"], max_diff)
            results["mean_diff"] = max(results["mean_diff"], mean_diff)

            if max_diff > tolerance:
                results["passed"] = False

    else:
        # Single output
        diff = np.abs(original_output - exported_output)
        results["max_diff"] = float(np.max(diff))
        results["mean_diff"] = float(np.mean(diff))
        results["passed"] = results["max_diff"] <= tolerance
        results["details"].append({
            "shape": original_output.shape,
            "max_diff": results["max_diff"],
            "mean_diff": results["mean_diff"],
            "passed": results["passed"],
        })

    return results


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    logger.info("=" * 60)
    logger.info("Export Validation")
    logger.info("=" * 60)
    logger.info(f"Original: {args.original}")
    logger.info(f"Exported: {args.exported}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Tolerance: {args.tolerance}")

    # Load models
    logger.info("Loading original model...")
    original_model = load_original_model(args.model, args.original, device, args.input_size)

    logger.info("Loading exported model...")
    exported_model = load_exported_model(Path(args.exported), device)

    # Create dummy input
    dummy_input = torch.randn(args.batch_size, 3, args.input_size, args.input_size, device=device)

    # Test with random inputs
    logger.info(f"Running validation with {args.num_samples} random samples...")

    all_passed = True
    max_diffs = []

    for i in range(args.num_samples):
        # Random input
        test_input = torch.randn_like(dummy_input)

        # Run inference
        orig_out = run_original_inference(original_model, test_input)
        exp_out = run_exported_inference(exported_model, test_input)

        # Compare
        comparison = compare_outputs(orig_out, exp_out, args.tolerance)

        max_diffs.append(comparison["max_diff"])

        if not comparison["passed"]:
            all_passed = False
            logger.warning(f"Sample {i}: MAX DIFF = {comparison['max_diff']:.6f} > {args.tolerance}")
            for detail in comparison["details"]:
                logger.warning(f"  {detail}")

        if i % 20 == 0:
            logger.info(f"  Progress: {i+1}/{args.num_samples}")

    # Summary
    max_diffs = np.array(max_diffs)

    logger.info("\n" + "=" * 60)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Samples tested: {args.num_samples}")
    logger.info(f"Tolerance: {args.tolerance}")
    logger.info(f"Max difference: {np.max(max_diffs):.6f}")
    logger.info(f"Mean difference: {np.mean(max_diffs):.6f}")
    logger.info(f"P95 difference: {np.percentile(max_diffs, 95):.6f}")
    logger.info(f"P99 difference: {np.percentile(max_diffs, 99):.6f}")
    logger.info(f"All passed: {'✅ YES' if all_passed else '❌ NO'}")

    if all_passed:
        logger.info("✅ Export validation PASSED - models are numerically equivalent")
        return 0
    else:
        logger.error("❌ Export validation FAILED - numerical differences exceed tolerance")
        return 1


if __name__ == "__main__":
    sys.exit(main())
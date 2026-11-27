import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.detection.evaluation import evaluate_checkpoint


class EvaluationTests(unittest.TestCase):
    def test_original_coco_coordinates_and_class_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "test"
            split.mkdir()
            Image.new("RGB", (80, 40), (255, 0, 0)).save(split / "image.png")
            weights = root / "local.pt"
            weights.write_bytes(b"fixture")
            data = {"categories": [{"id": 19, "name": "drone"}],
                    "images": [{"id": 7, "width": 80, "height": 40, "file_name": "image.png"}],
                    "annotations": [{"id": 1, "image_id": 7, "category_id": 19, "bbox": [10, 5, 20, 15]}]}
            (split / "annotations.json").write_text(json.dumps(data))
            fake_coco = ModuleType("pycocotools.coco")
            fake_coco.COCO = Mock
            fake_eval = ModuleType("pycocotools.cocoeval")
            scorer = Mock(stats=[1.0, 1.0], evalImgs=[{
                "aRng": [0, 100], "dtMatches": np.array([[1.0]]),
                "dtIgnore": np.array([[False]]), "gtIgnore": np.array([0]),
            }], params=SimpleNamespace(areaRng=[[0, 100]]))
            fake_eval.COCOeval = Mock(return_value=scorer)
            box = lambda value: SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: value))
            model = Mock()
            model.predict.return_value = [SimpleNamespace(
                names={0: "drone"},
                boxes=SimpleNamespace(xyxy=box([[10, 5, 30, 20]]), cls=box([0]), conf=box([0.9])),
            )]
            detector = Mock(class_names=["drone"], _ultralytics_model=model)
            with patch.dict(sys.modules, {"pycocotools.coco": fake_coco, "pycocotools.cocoeval": fake_eval}):
                with patch("src.detection.base.ModelFactory.create", return_value=detector):
                    result = evaluate_checkpoint("yolo11n", weights, root, "test")
                    self.assertEqual(result["predictions"], [{"image_id": 7, "category_id": 19,
                                                            "bbox": [10, 5, 20, 15], "score": 0.9}])
                    self.assertEqual(model.predict.call_args.args[0][0, 0].tolist(), [0, 0, 255])
                    self.assertEqual(result["recall"], 1)
                    detector.class_names = ["airplane"]
                    with self.assertRaisesRegex(ValueError, "mapping is missing: drone"):
                        evaluate_checkpoint("yolo11n", weights, root, "test")
            with self.assertRaisesRegex(ValueError, "checkpoint missing"):
                evaluate_checkpoint("yolo11n", root / "absent.pt", root, "test")

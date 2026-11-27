# Appendix code extraction

**Project:** High Altitude Performance Optimisation and Robust Design of Anti-Drone System  
**Programme:** B.Tech CSE (AI & ML)

This document uses static inspection of the local project. Each code block is a verbatim contiguous source excerpt. Blocks beginning inside a function preserve their original indentation and depend on surrounding code. Line numbers refer to the inspected files. The registry listing includes YAML because that is its actual format.


## Listing A2.1: Detection Model Configuration and Registry


**Source file** ? configs/main.yaml

**Function/class** ? model_registry.models

**Source lines** ? 67–117

**Purpose** ? The configuration declares the YOLO checkpoints and the startup model. The API resolves the selected entry and loads its configured weights through the model factory.

**Actual YAML code**

```yaml

# Model Registry
model_registry:
  models:
    - id: "yolo11n"
      training_status: "coco"
      name: "YOLO11 Nano"
      type: "yolo"
      config: "model/yolo.yaml"
      weights: "yolo11n.pt"
      description: "Fastest YOLO variant, optimized for edge deployment"
      params_m: 2.6
      flops_b: 6.5

    - id: "drone_yolo11n"
      training_status: "verified_drone"
      name: "Drone YOLO11 Nano"
      type: "yolo"
      config: "model/yolo.yaml"
      weights: "models/weights/yolo11n_drone.pt"
      description: "Published YOLO11 Nano checkpoint trained for the drone class"

    - id: "drone_yolo11s"
      training_status: "coco"
      name: "YOLO11 Small (COCO Alias)"
      type: "yolo"
      config: "model/yolo.yaml"
      weights: "yolo11s.pt"
      description: "Temporary pretrained YOLO11 Small for pipeline testing; not drone-specific"
      params_m: 9.4
      flops_b: 21.5

    - id: "yolo11s"
      training_status: "coco"
      name: "YOLO11 Small"
      type: "yolo"
      config: "model/yolo.yaml"
      weights: "yolo11s.pt"
      description: "Balanced speed/accuracy for real-time detection"
      params_m: 9.4
      flops_b: 21.5

    - id: "yolo11m"
      training_status: "coco"
      name: "YOLO11 Medium"
      type: "yolo"
      config: "model/yolo.yaml"
      weights: "yolo11m.pt"
      description: "Higher accuracy for challenging conditions"
      params_m: 20.1
      flops_b: 68.0
```

**Implementation notes** ? The YAML block keeps the complete group of YOLO entries together. Availability of other entries is listed below. ModelFactory and get_config are project helpers.


**Source file** ? configs/main.yaml

**Function/class** ? default_model

**Source lines** ? 145–147

**Purpose** ? The configuration declares the YOLO checkpoints and the startup model. The API resolves the selected entry and loads its configured weights through the model factory.

**Actual YAML code**

```yaml

# Default model for inference
default_model: "drone_yolo11n"
```

**Implementation notes** ? The YAML block keeps the complete group of YOLO entries together. Availability of other entries is listed below. ModelFactory and get_config are project helpers.


**Source file** ? src/api/routes/detection.py

**Function/class** ? get_detector

**Source lines** ? 78–106

**Purpose** ? The configuration declares the YOLO checkpoints and the startup model. The API resolves the selected entry and loads its configured weights through the model factory.

**Actual Python code**

```python
def get_detector(model_id: str):
    """Get or create detector instance for model."""
    global _active_detector, _active_model_id

    if _active_model_id != model_id or _active_detector is None:
        config = get_config()
        model_config = config.get_model_config(model_id)
        registry_info = model_config['registry_info']
        model_type = registry_info['type']

        # Create detector based on type
        detector = ModelFactory.create(
            model_type=model_type,
            model_id=model_id,
            config=model_config,
            device=config.get('inference.device', 'auto'),
            half=config.get('inference.half_precision', True),
        )

        # Load weights
        weights_path = registry_info.get('weights')
        if weights_path:
            detector.load_model(weights_path)

        _active_detector = detector
        _active_model_id = model_id
        logger.info(f"Switched to model: {model_id} ({model_type})")

    return _active_detector
```

**Implementation notes** ? The YAML block keeps the complete group of YOLO entries together. Availability of other entries is listed below. ModelFactory and get_config are project helpers.


## Listing A2.2: YOLO11-Based Drone Detection Implementation


**Source file** ? src/detection/yolo_detector.py

**Function/class** ? YOLODetector.load_model

**Source lines** ? 53–84

**Purpose** ? The wrapper loads an Ultralytics model and uses the checkpoint class names. It passes inference thresholds to Ultralytics and converts the returned boxes into application records.

**Actual Python code**

```python
    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load YOLO model weights."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Ultralytics not installed. Run: pip install ultralytics")

        if weights_path is None:
            # Use default weights from config
            weights_path = self.config.get('model', {}).get('weights', f'{self.variant}.pt')

        weights_path = Path(weights_path)

        logger.info(f"Loading YOLO model from {weights_path}")

        # Load model
        self._ultralytics_model = YOLO(str(weights_path), task=self.task)

        # Move to device
        if self.device != "auto":
            self._ultralytics_model.to(self.device)

        # Enable half precision if requested
        if self.half and self.device not in ["cpu", "mps"]:
            self._ultralytics_model.model.half()

        # Update class names from model
        if hasattr(self._ultralytics_model, 'names'):
            self.class_names = list(self._ultralytics_model.names.values())
            self.num_classes = len(self.class_names)

        logger.info(f"YOLO model loaded: {self.variant}, classes: {self.class_names}")
```

**Implementation notes** ? The inference and parsing blocks are longer so the call arguments, result construction, and coordinate handling remain visible. Ultralytics itself is an external dependency.


**Source file** ? src/detection/yolo_detector.py

**Function/class** ? YOLODetector.predict

**Source lines** ? 86–135

**Purpose** ? The wrapper loads an Ultralytics model and uses the checkpoint class names. It passes inference thresholds to Ultralytics and converts the returned boxes into application records.

**Actual Python code**

```python
    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        **kwargs
    ) -> InferenceResult:
        """Run inference on a single image."""
        import time

        if self._ultralytics_model is None:
            self.load_model()

        # Convert input to numpy array
        img_array = self._prepare_image(image)
        h, w = img_array.shape[:2]

        # Run inference
        start_time = time.perf_counter()

        results = self._ultralytics_model.predict(
            source=img_array,
            conf=conf_thres,
            iou=iou_thres,
            max_det=max_det,
            device=self.device if self.device != "auto" else None,
            agnostic_nms=self.agnostic_nms,
            augment=self.augment,
            verbose=False,
            **{**prediction_precision_options(self.half), **kwargs}
        )

        inference_time = (time.perf_counter() - start_time) * 1000  # ms

        # Parse results
        detections = self._parse_results(results[0], w, h)

        return InferenceResult(
            detections=detections,
            inference_time_ms=inference_time,
            image_width=w,
            image_height=h,
            model_id=self.model_id,
            metadata={
                'variant': self.variant,
                'device': str(self.device),
                'half': self.half,
            }
        )
```

**Implementation notes** ? The inference and parsing blocks are longer so the call arguments, result construction, and coordinate handling remain visible. Ultralytics itself is an external dependency.


**Source file** ? src/detection/yolo_detector.py

**Function/class** ? YOLODetector._parse_results

**Source lines** ? 209–257

**Purpose** ? The wrapper loads an Ultralytics model and uses the checkpoint class names. It passes inference thresholds to Ultralytics and converts the returned boxes into application records.

**Actual Python code**

```python
    def _parse_results(self, result, img_width: int, img_height: int) -> List[DetectionResult]:
        """Parse Ultralytics results into DetectionResult objects."""
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xywhn.cpu().numpy()  # normalized xywh
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
            x_center, y_center, width, height = box

            # Clamp to [0, 1]
            x_center = np.clip(x_center, 0, 1)
            y_center = np.clip(y_center, 0, 1)
            width = np.clip(width, 0, 1)
            height = np.clip(height, 0, 1)

            # Absolute coordinates
            x_min = int((x_center - width / 2) * img_width)
            y_min = int((y_center - height / 2) * img_height)
            x_max = int((x_center + width / 2) * img_width)
            y_max = int((y_center + height / 2) * img_height)

            # Clamp to image bounds
            x_min = max(0, min(x_min, img_width - 1))
            y_min = max(0, min(y_min, img_height - 1))
            x_max = max(0, min(x_max, img_width))
            y_max = max(0, min(y_max, img_height))

            class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

            detections.append(DetectionResult(
                class_id=int(cls_id),
                class_name=class_name,
                confidence=float(conf),
                x_center=float(x_center),
                y_center=float(y_center),
                width=float(width),
                height=float(height),
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
            ))

        return detections
```

**Implementation notes** ? The inference and parsing blocks are longer so the call arguments, result construction, and coordinate handling remain visible. Ultralytics itself is an external dependency.


## Listing A2.3: Environmental Risk Assessment Implementation


**Source file** ? src/environmental/risk/risk_calculator.py

**Function/class** ? RiskCalculator.__init__

**Source lines** ? 87–116

**Purpose** ? The calculator maps validated sensor measurements to per-parameter scores using configured bands. It computes a weighted score, then applies the configured category boundaries and the critical-parameter override.

**Actual Python code**

```python
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or get_config().load_config("sensors.yaml", "environmental")

        # Load thresholds
        self.thresholds = self._load_thresholds()

        # Load weights
        self.weights = self.config.get('risk_weights', {
            'temperature': 0.20,
            'pressure': 0.15,
            'humidity': 0.15,
            'wind_speed': 0.25,
            'vibration': 0.25,
        })

        # Load risk levels
        self.risk_levels = self.config.get('risk_levels', [
            {'name': 'NORMAL', 'score_max': 0.25},
            {'name': 'MODERATE', 'score_max': 0.50},
            {'name': 'HIGH', 'score_max': 0.75},
            {'name': 'CRITICAL', 'score_max': 1.00},
        ])

        # Load recommendations
        self.recommendations = self.config.get('safety_recommendations', {})

        # Normalize weights
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}
```

**Implementation notes** ? These excerpts preserve both scoring branches and the full assessment function because boundary and missing-input behavior depends on the complete control flow. Threshold loading is at lines 118?137.


**Source file** ? src/environmental/risk/risk_calculator.py

**Function/class** ? RiskCalculator.calculate_parameter_score and _calculate_upper_bound_score

**Source lines** ? 139–183

**Purpose** ? The calculator maps validated sensor measurements to per-parameter scores using configured bands. It computes a weighted score, then applies the configured category boundaries and the critical-parameter override.

**Actual Python code**

```python
    def calculate_parameter_score(
        self,
        value: float,
        threshold: RiskThresholds
    ) -> Tuple[float, RiskLevel]:
        """Calculate risk score for a single parameter (0.0 to 1.0)."""
        # For parameters with only upper bounds (wind_speed, vibration)
        if threshold.normal_min is None:
            return self._calculate_upper_bound_score(value, threshold)
        else:
            return self._calculate_bounded_score(value, threshold)

    def _calculate_upper_bound_score(self, value: float, threshold: RiskThresholds) -> Tuple[float, RiskLevel]:
        """Calculate score for upper-bound only parameters."""
        if value <= threshold.normal_max:
            # Normal range: 0.0 to 0.25
            score = (value / threshold.normal_max) * 0.25 if threshold.normal_max > 0 else 0.0
            return min(score, 0.25), RiskLevel.NORMAL

        elif value <= threshold.moderate_max:
            # Moderate range: 0.25 to 0.50
            range_size = threshold.moderate_max - threshold.normal_max
            if range_size > 0:
                score = 0.25 + ((value - threshold.normal_max) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        elif value <= threshold.high_max:
            # High range: 0.50 to 0.75
            range_size = threshold.high_max - threshold.moderate_max
            if range_size > 0:
                score = 0.50 + ((value - threshold.moderate_max) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        else:
            # Critical range: 0.75 to 1.0
            range_size = threshold.critical_max - threshold.high_max
            if range_size > 0:
                score = 0.75 + min(1.0, (value - threshold.high_max) / range_size) * 0.25
            else:
                score = 0.875
            return min(score, 1.0), RiskLevel.CRITICAL
```

**Implementation notes** ? These excerpts preserve both scoring branches and the full assessment function because boundary and missing-input behavior depends on the complete control flow. Threshold loading is at lines 118?137.


**Source file** ? src/environmental/risk/risk_calculator.py

**Function/class** ? RiskCalculator._calculate_bounded_score

**Source lines** ? 185–243

**Purpose** ? The calculator maps validated sensor measurements to per-parameter scores using configured bands. It computes a weighted score, then applies the configured category boundaries and the critical-parameter override.

**Actual Python code**

```python
    def _calculate_bounded_score(self, value: float, threshold: RiskThresholds) -> Tuple[float, RiskLevel]:
        """Calculate score for parameters with both upper and lower bounds."""
        # Check if within normal range
        if (threshold.normal_min is not None and value >= threshold.normal_min and
            threshold.normal_max is not None and value <= threshold.normal_max):
            # Normal: score based on distance from center
            center = (threshold.normal_min + threshold.normal_max) / 2
            max_dev = max(center - threshold.normal_min, threshold.normal_max - center)
            deviation = abs(value - center)
            score = (deviation / max_dev) * 0.25 if max_dev > 0 else 0.0
            return min(score, 0.25), RiskLevel.NORMAL

        # Check moderate range (below normal)
        if (threshold.moderate_min is not None and value >= threshold.moderate_min and
            threshold.normal_min is not None and value < threshold.normal_min):
            range_size = threshold.normal_min - threshold.moderate_min
            if range_size > 0:
                score = 0.25 + ((threshold.normal_min - value) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        # Check moderate range (above normal)
        if (threshold.normal_max is not None and value > threshold.normal_max and
            threshold.moderate_max is not None and value <= threshold.moderate_max):
            range_size = threshold.moderate_max - threshold.normal_max
            if range_size > 0:
                score = 0.25 + ((value - threshold.normal_max) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        # Check high range (below moderate)
        if (threshold.high_min is not None and value >= threshold.high_min and
            threshold.moderate_min is not None and value < threshold.moderate_min):
            range_size = threshold.moderate_min - threshold.high_min
            if range_size > 0:
                score = 0.50 + ((threshold.moderate_min - value) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        # Check high range (above moderate)
        if (threshold.moderate_max is not None and value > threshold.moderate_max and
            threshold.high_max is not None and value <= threshold.high_max):
            range_size = threshold.high_max - threshold.moderate_max
            if range_size > 0:
                score = 0.50 + ((value - threshold.moderate_max) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        # Critical range
        if (threshold.critical_min is not None and value < threshold.critical_min) or \
           (threshold.critical_max is not None and value > threshold.critical_max):
            return 1.0, RiskLevel.CRITICAL

        # Default to high if in gap
        return 0.75, RiskLevel.HIGH
```

**Implementation notes** ? These excerpts preserve both scoring branches and the full assessment function because boundary and missing-input behavior depends on the complete control flow. Threshold loading is at lines 118?137.


**Source file** ? src/environmental/risk/risk_calculator.py

**Function/class** ? RiskCalculator.assess

**Source lines** ? 245–314

**Purpose** ? The calculator maps validated sensor measurements to per-parameter scores using configured bands. It computes a weighted score, then applies the configured category boundaries and the critical-parameter override.

**Actual Python code**

```python
    def assess(
        self,
        temperature_c: Optional[float] = None,
        pressure_hpa: Optional[float] = None,
        humidity_percent: Optional[float] = None,
        wind_speed_ms: Optional[float] = None,
        vibration_g: Optional[float] = None,
    ) -> RiskAssessment:
        """Perform complete risk assessment."""
        import time

        readings = {
            "temperature": temperature_c, "pressure": pressure_hpa,
            "humidity": humidity_percent, "wind_speed": wind_speed_ms,
            "vibration": vibration_g,
        }
        minimum = {"temperature": -273.15, "pressure": 0, "humidity": 0,
                   "wind_speed": 0, "vibration": 0}
        parameter_scores = []
        unavailable = []
        for parameter, value in readings.items():
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < minimum[parameter]
                or (parameter == "humidity" and value > 100)
                or (parameter == "pressure" and value == 0)
                or parameter not in self.thresholds
            ):
                unavailable.append(parameter)
                continue
            threshold = self.thresholds[parameter]
            score, level = self.calculate_parameter_score(value, threshold)
            parameter_scores.append(RiskScore(parameter, value, score, level, threshold))

        # Calculate weighted overall score
        overall_score = 0.0
        total_weight = 0.0

        for ps in parameter_scores:
            weight = self.weights.get(ps.parameter, 0.0)
            overall_score += ps.score * weight
            total_weight += weight

        if total_weight > 0:
            overall_score /= total_weight

        # Determine overall level
        overall_level = RiskLevel.NORMAL
        for level_config in self.risk_levels:
            if overall_score <= level_config['score_max']:
                overall_level = RiskLevel(level_config['name'])
                break

        critical = [ps.parameter for ps in parameter_scores if ps.level == RiskLevel.CRITICAL]
        if critical:
            overall_level = RiskLevel.CRITICAL
        elif unavailable:
            overall_level = None
        recommendations = self.recommendations.get(overall_level.value, []) if overall_level else []

        return RiskAssessment(
            overall_score=None if unavailable else max(0.0, min(1.0, overall_score)),
            overall_level=overall_level,
            parameter_scores=parameter_scores,
            weights=self.weights.copy(),
            timestamp=time.time(),
            recommendations=recommendations,
            unavailable_parameters=unavailable,
            critical_parameters=critical,
        )
```

**Implementation notes** ? These excerpts preserve both scoring branches and the full assessment function because boundary and missing-input behavior depends on the complete control flow. Threshold loading is at lines 118?137.


## Listing A3.1: SQLite Database Configuration and Record Management


**Source file** ? src/utils/database.py

**Function/class** ? DatabaseManager.__init__

**Source lines** ? 291–323

**Purpose** ? SQLAlchemy creates the database engine and session factory. The video worker inserts a detection row and its associated bounding boxes in a per-frame transaction.

**Actual Python code**

```python
    def __init__(self, database_url: Optional[str] = None):
        self.config = get_config()

        if database_url is None:
            db_path = Path(self.config.get('database.path', 'data/drone_detection.db'))
            if not db_path.is_absolute():
                db_path = self.config.project_root / db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            database_url = f"sqlite:///{db_path}"

        engine_options = {
            "echo": self.config.get('database.echo', False),
        }
        url = make_url(database_url)
        if url.get_backend_name() == "sqlite":
            engine_options["connect_args"] = {"check_same_thread": False}
            # Only an in-memory database needs every session to share one connection.
            if url.database in (None, "", ":memory:"):
                engine_options["poolclass"] = StaticPool
        else:
            engine_options.update({
                "pool_size": self.config.get('database.pool_size', 5),
                "max_overflow": self.config.get('database.max_overflow', 10),
            })

        self.engine = create_engine(database_url, **engine_options)

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            class_=Session
        )
```

**Implementation notes** ? The worker excerpt starts inside a loop and uses the current inference result, model, and frame index. The application schema and configured database path are described below.


**Source file** ? src/utils/database.py

**Function/class** ? DatabaseManager.get_session and get_session_sync

**Source lines** ? 333–347

**Purpose** ? SQLAlchemy creates the database engine and session factory. The video worker inserts a detection row and its associated bounding boxes in a per-frame transaction.

**Actual Python code**

```python
    def get_session(self) -> Generator[Session, None, None]:
        """Get a database session."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_session_sync(self) -> Session:
        """Get a synchronous database session (caller must close)."""
        return self.SessionLocal()
```

**Implementation notes** ? The worker excerpt starts inside a loop and uses the current inference result, model, and frame index. The application schema and configured database path are described below.


**Source file** ? src/api/routes/detection.py

**Function/class** ? _process_video_job (frame transaction excerpt)

**Source lines** ? 522–558

**Purpose** ? SQLAlchemy creates the database engine and session factory. The video worker inserts a detection row and its associated bounding boxes in a per-frame transaction.

**Actual Python code**

```python
                # Save to database
                session = db_manager.get_session_sync()
                try:
                    detection_record = Detection(
                        media_type=MediaType.VIDEO,
                        source_path=video_path,
                        frame_number=frame_idx,
                        model_id=model_id,
                        model_type=model_type,
                        num_detections=len(result.detections),
                        max_confidence=result.get_max_confidence(),
                        avg_confidence=result.get_avg_confidence(),
                        inference_time_ms=result.inference_time_ms,
                    )
                    session.add(detection_record)
                    session.flush()

                    for det in result.detections:
                        bbox = BoundingBox(
                            detection_id=detection_record.id,
                            class_id=det.class_id,
                            class_name=det.class_name,
                            confidence=det.confidence,
                            x_center=det.x_center,
                            y_center=det.y_center,
                            width=det.width,
                            height=det.height,
                            x_min=det.x_min,
                            y_min=det.y_min,
                            x_max=det.x_max,
                            y_max=det.y_max,
                        )
                        session.add(bbox)

                    session.commit()
                finally:
                    session.close()
```

**Implementation notes** ? The worker excerpt starts inside a loop and uses the current inference result, model, and frame index. The application schema and configured database path are described below.


## Listing A3.2: FastAPI Endpoint Implementation


**Source file** ? src/api/routes/detection.py

**Function/class** ? detect_image (request validation and inference excerpt)

**Source lines** ? 169–211

**Purpose** ? The image route accepts a multipart upload and invokes the active or specified detector. The video route checks the extension, saves the upload, registers job state, and schedules background work.

**Actual Python code**

```python
@router.post("/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(300),
    save_result: bool = Form(False),
    db: Session = Depends(get_database),
):
    """Detect drones in uploaded image."""
    # Validate file type
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

    # Get model
    model_id = model_id or _active_model_id
    detector = get_detector(model_id)

    # Save uploaded file temporarily
    job_id = str(uuid.uuid4())
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{job_id}{file_ext}"

    try:
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)

        # Run inference
        result: InferenceResult = detector.predict(
            temp_path,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
        )

        # Save to database
        db_manager = get_db_manager()
        session = db_manager.get_session_sync()
```

**Implementation notes** ? The video endpoint is shown as one longer block to retain job initialization and scheduling. The image result persistence and response continue after the excerpt.


**Source file** ? src/api/routes/detection.py

**Function/class** ? detect_video (upload and scheduling excerpt)

**Source lines** ? 322–392

**Purpose** ? The image route accepts a multipart upload and invokes the active or specified detector. The video route checks the extension, saves the upload, registers job state, and schedules background work.

**Actual Python code**

```python
@router.post("/video")
def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(300),
    sample_rate: int = Form(1, ge=1),  # Process every Nth frame
):
    """Start video detection job (async)."""
    # Validate file type
    allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file_ext}")

    model_id = model_id or _active_model_id
    job_id = str(uuid.uuid4())

    # Save video file
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    video_path = temp_dir / f"{job_id}{file_ext}"

    try:
        with video_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
    except OSError:
        video_path.unlink(missing_ok=True)
        raise

    with _video_jobs_lock:
        finished = [
            key for key, state in _video_jobs.items()
            if state["status"] in ("completed", "failed")
        ]
        for key in finished[:-100]:
            del _video_jobs[key]
        _video_jobs[job_id] = {
            "status": "queued",
            "model_id": model_id,
            "decoded_frames": 0,
            "processed_frames": 0,
            "total_frames": None,
            "error": None,
            "source_path": str(video_path),
            "sample_rate": sample_rate,
            "drone_detections": 0,
            "frames_with_drones": 0,
            "annotated_ready": False,
        }

    # Queue background processing
    background_tasks.add_task(
        process_video_job,
        job_id=job_id,
        video_path=str(video_path),
        model_id=model_id,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        max_det=max_det,
        sample_rate=sample_rate,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Video detection job started",
        "check_status_url": f"/api/v1/detect/results/{job_id}",
    }
```

**Implementation notes** ? The video endpoint is shown as one longer block to retain job initialization and scheduling. The image result persistence and response continue after the excerpt.


## Listing A3.3: Background Video Processing and Progress Tracking


**Source file** ? src/api/routes/detection.py

**Function/class** ? _update_video_job and module state

**Source lines** ? 41–55

**Purpose** ? The FastAPI background callback hands synchronous processing to a bounded worker thread. The worker samples inference frames, encodes the video, and updates status, while the status endpoint exposes job progress.

**Actual Python code**

```python

# Active model instance
_active_detector = None
_active_model_id = get_config().get('default_model', 'yolo11n')


# One video at a time avoids competing CPU inference jobs in this API worker.
_video_worker = anyio.CapacityLimiter(1)
_video_jobs = {}
_video_jobs_lock = Lock()


def _update_video_job(job_id: str, **fields):
    with _video_jobs_lock:
        _video_jobs[job_id].update(fields)
```

**Implementation notes** ? A separate block in A3.1 shows frame persistence. The omitted encoder setup and timing helper use OpenCV, FFmpeg, and FFprobe. Progress is in memory, and sampled box counts do not measure unique objects.


**Source file** ? src/api/routes/detection.py

**Function/class** ? process_video_job

**Source lines** ? 395–407

**Purpose** ? The FastAPI background callback hands synchronous processing to a bounded worker thread. The worker samples inference frames, encodes the video, and updates status, while the status endpoint exposes job progress.

**Actual Python code**

```python
async def process_video_job(
    job_id: str,
    video_path: str,
    model_id: str,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
):
    await anyio.to_thread.run_sync(
        _process_video_job, job_id, video_path, model_id, conf_thres,
        iou_thres, max_det, sample_rate, limiter=_video_worker,
    )
```

**Implementation notes** ? A separate block in A3.1 shows frame persistence. The omitted encoder setup and timing helper use OpenCV, FFmpeg, and FFprobe. Progress is in memory, and sampled box counts do not measure unique objects.


**Source file** ? src/api/routes/detection.py

**Function/class** ? _process_video_job (sampled inference)

**Source lines** ? 513–520

**Purpose** ? The FastAPI background callback hands synchronous processing to a bounded worker thread. The worker samples inference frames, encodes the video, and updates status, while the status endpoint exposes job progress.

**Actual Python code**

```python
            if frame_idx % sample_rate == 0:
                # Run inference
                result = detector.predict(
                    frame,
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    max_det=max_det,
                )
```

**Implementation notes** ? A separate block in A3.1 shows frame persistence. The omitted encoder setup and timing helper use OpenCV, FFmpeg, and FFprobe. Progress is in memory, and sampled box counts do not measure unique objects.


**Source file** ? src/api/routes/detection.py

**Function/class** ? _process_video_job (progress and successful completion)

**Source lines** ? 560–590

**Purpose** ? The FastAPI background callback hands synchronous processing to a bounded worker thread. The worker samples inference frames, encodes the video, and updates status, while the status endpoint exposes job progress.

**Actual Python code**

```python
                drone_count = sum(det.class_name.casefold() == "drone" for det in result.detections)
                drone_detections += drone_count
                frames_with_drones += bool(drone_count)
                _draw_video_boxes(frame, result.detections)
                if time.monotonic() - last_preview >= 0.75:
                    ok, jpeg = cv2.imencode(".jpg", frame)
                    if ok:
                        with _video_jobs_lock:
                            _video_jobs[job_id]["preview_jpeg"] = jpeg.tobytes()
                        last_preview = time.monotonic()
                processed_count += 1

            encoder.stdin.write(frame.tobytes())
            frame_idx += 1
            _update_video_job(
                job_id, decoded_frames=frame_idx, processed_frames=processed_count,
                drone_detections=drone_detections, frames_with_drones=frames_with_drones,
            )

        if not frame_idx:
            raise ValueError("No decodable frames in the uploaded video")
        if frame_idx != probe_frames:
            raise ValueError(f"Decoder returned {frame_idx} frames but timing metadata has {probe_frames}.")
        if frame_count > 0 and frame_idx < frame_count:
            _update_video_job(job_id, warning=f"Decoder returned {frame_idx} of {frame_count} reported frames. The source frame count may be inaccurate or the video may be truncated.")
        encoder.stdin.close()
        if encoder.wait(timeout=60) != 0:
            raise RuntimeError("FFmpeg failed to encode the annotated video")
        pending.replace(output)
        _update_video_job(job_id, status="completed", annotated_ready=True)
        logger.info(f"Video job {job_id} completed: {processed_count} frames processed")
```

**Implementation notes** ? A separate block in A3.1 shows frame persistence. The omitted encoder setup and timing helper use OpenCV, FFmpeg, and FFprobe. Progress is in memory, and sampled box counts do not measure unique objects.


**Source file** ? src/api/routes/detection.py

**Function/class** ? get_detection_results (status-only response)

**Source lines** ? 627–639

**Purpose** ? The FastAPI background callback hands synchronous processing to a bounded worker thread. The worker samples inference frames, encodes the video, and updates status, while the status endpoint exposes job progress.

**Actual Python code**

```python
@router.get("/results/{result_key}")
def get_detection_results(result_key: str, include_results: bool = True, job_id: Optional[str] = None):
    """Return recent detections or the latest records for a tracked video."""
    job_id = (job_id or "latest") if result_key == "latest" else result_key
    with _video_jobs_lock:
        job = _video_jobs.get(job_id, {}).copy()
    job.pop("preview_jpeg", None)
    source_path = job.pop("source_path", None)
    if not include_results:
        if not job:
            raise HTTPException(status_code=404, detail="Video job status is unavailable")
        return {"job_id": job_id, **job}
    db_manager = get_db_manager()
```

**Implementation notes** ? A separate block in A3.1 shows frame persistence. The omitted encoder setup and timing helper use OpenCV, FFmpeg, and FFprobe. Progress is in memory, and sampled box counts do not measure unique objects.


## Listing A3.4: Streamlit Video Upload and Progress Display


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? render_video_detection

**Source lines** ? 286–316

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
def render_video_detection(config: Dict[str, Any]):
    """Render video detection interface."""
    with st.container(border=True, key="video_controls"):
        panel_heading("Video Input")
        upload_col, settings_col = st.columns([2, 1], gap="small")
        with upload_col:
            uploaded_file = st.file_uploader(
                "Upload a video",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="Supported formats: MP4, AVI, MOV, MKV, WebM",
            )
        if uploaded_file is not None:
            st.session_state.video_source = (uploaded_file.name, uploaded_file.type, uploaded_file.getvalue())
        source = st.session_state.get("video_source")
        sample_rate = settings_col.number_input(
            "Process every N frames", 1, 30, 1, key="vid_sample",
            help="Every frame stays in the output. Only sampled frames receive inference and boxes.",
        )
        if source and uploaded_file is None:
            upload_col.caption(f"Retained upload: {source[0]}")
        if settings_col.button("Start Video Detection", type="primary", disabled=source is None, width="stretch"):
            with st.spinner("Uploading video..."):
                job_id = start_video_detection(source, config["conf_thres"],
                                               config["iou_thres"], config["max_det"], sample_rate)
            if job_id:
                st.session_state.video_detection_job = job_id
                st.session_state.pop("video_detection_terminal", None)
                st.session_state.pop("video_annotated_bytes", None)
                st.session_state.video_job_source = source

    render_video_comparison(source, st.session_state.get("video_detection_job"))
```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? render_video_comparison (panel rendering excerpt)

**Source lines** ? 342–359

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
        </style>
        """, unsafe_allow_html=True)
        left, right = st.columns(2, gap="small")
        with left, st.container(border=True):
            panel_heading("Original Video")
            if original:
                st.video(original[2], width="stretch")
            else:
                st.caption("Upload a video to preview it.")
        with right, st.container(border=True):
            panel_heading("Annotated Detection Video")
            output = st.container()
            if not job_id:
                output.caption("Start detection to generate the annotated video.")
    if job_id:
        if original:
            st.caption(f"Video job for {original[0]}")
        render_video_progress(job_id, output)
```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? render_video_progress (polling)

**Source lines** ? 362–390

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
def render_video_progress(job_id: str, output):
    """Read job status and render metrics below the matched players."""
    job = st.session_state.get("video_detection_terminal")
    if not job or job["job_id"] != job_id:
        try:
            response = requests.get(
                f"{API_BASE_URL}/detect/results/{job_id}",
                params={"include_results": False},
                timeout=3,
            )
            if response.status_code == 404:
                st.warning("Video job status is unavailable. The API may have restarted.")
                return
            response.raise_for_status()
            job = response.json()
        except requests.exceptions.RequestException:
            st.warning("Could not read video progress. Retrying automatically.")
            return
        if job["status"] in {"completed", "failed"}:
            st.session_state.video_detection_terminal = job

    status = job["status"]
    processed = job["processed_frames"]
    if status == "failed":
        output.error(f"Video failed after {processed} analyzed frames. {job['error']}")
        return
    if status == "queued":
        output.info("Video queued")
        return
```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? render_video_progress (metrics and completion)

**Source lines** ? 391–423

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
    decoded = job["decoded_frames"]
    total = job["total_frames"]
    drones = job["drone_detections"]
    frames_with_drones = job["frames_with_drones"]
    coverage = f"{100 * frames_with_drones / processed:.1f}%" if processed else "Pending"
    detected_col, analyzed_col, coverage_col = st.columns(3, gap="small")
    detected_col.metric("Frames with drone detections", frames_with_drones)
    analyzed_col.metric("Frames analyzed", processed)
    coverage_col.metric("Detection coverage (%)", coverage,
                        help="Percentage of analyzed frames containing at least one drone detection.")
    st.caption(f"Unique drones: Not tracked | Drone bounding-box instances: {drones} (across analyzed frames)")
    st.caption(f"{decoded} frames decoded | Sampling: every {job['sample_rate']} frame(s)")
    if job.get("warning"):
        st.warning(job["warning"])
    if status == "running":
        if total:
            st.progress(min(decoded / total, 1.0), text=f"{decoded}/{total} frames read | {processed} analyzed")
        else:
            st.info("Processing video")
        try:
            preview = requests.get(f"{API_BASE_URL}/detect/video/{job_id}/preview", timeout=2)
            if preview.ok:
                output.image(preview.content, caption="Latest analyzed frame", width="stretch")
        except requests.exceptions.RequestException:
            pass
    elif status == "completed":
        st.success(f"Video completed. {processed} frames processed.")
        if not drones:
            st.info("No drones detected in the analyzed frames at the selected confidence threshold.")
        if job.get("annotated_ready"):
            with output:
                show_annotated_video(job_id)

```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? show_annotated_video

**Source lines** ? 425–438

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
def show_annotated_video(job_id: str):
    data = st.session_state.get("video_annotated_bytes")
    if data is None:
        try:
            response = requests.get(f"{API_BASE_URL}/detect/video/{job_id}/annotated", timeout=60)
            response.raise_for_status()
            data = response.content
            st.session_state.video_annotated_bytes = data
        except requests.exceptions.RequestException:
            st.warning("Could not fetch the annotated MP4. Retrying automatically.")
            return
    st.video(data, width="stretch")
    st.download_button("Download annotated MP4", data, file_name=f"{job_id}-annotated.mp4",
                       mime="video/mp4", on_click="ignore")
```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


**Source file** ? src/streamlit_app/pages/detection.py

**Function/class** ? start_video_detection

**Source lines** ? 441–465

**Purpose** ? The frontend submits a multipart video and keeps the upload and job identity in browser-session state. It polls job status and renders frame counts, derived coverage, preview, and the downloadable MP4.

**Actual Python code**

```python
def start_video_detection(
    source,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
) -> str:
    """Start video detection job."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/detect/video",
            files={"file": (source[0], source[2], source[1])},
            data={
                "conf_thres": conf_thres,
                "iou_thres": iou_thres,
                "max_det": max_det,
                "sample_rate": sample_rate,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json().get('job_id')
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to start video detection: {str(e)}")
        return None
```

**Implementation notes** ? The Streamlit fragment is declared at line 319. It calls the polling function independently of the upload controls. The requests library communicates with FastAPI. Status and artifact responses are handled in separate blocks.


## Appendix-to-source map

| Listing | Source files |
|---|---|
| Listing A2.1 | `configs/main.yaml`, `src/api/routes/detection.py` |
| Listing A2.2 | `src/detection/yolo_detector.py` |
| Listing A2.3 | `src/environmental/risk/risk_calculator.py` |
| Listing A3.1 | `src/utils/database.py`, `src/api/routes/detection.py` |
| Listing A3.2 | `src/api/routes/detection.py` |
| Listing A3.3 | `src/api/routes/detection.py` |
| Listing A3.4 | `src/streamlit_app/pages/detection.py` |

## Verified implementation details

### Models

| Registry ID | Configured checkpoint | Local file |
|---|---|---|
| yolo11n | yolo11n.pt | Present |
| drone_yolo11n | models/weights/yolo11n_drone.pt | Present |
| drone_yolo11s | yolo11s.pt | Present |
| yolo11s | yolo11s.pt | Present |
| yolo11m | yolo11m.pt | Present |
| faster_rcnn_r50 | models/faster_rcnn/weights/best.pth | Missing |
| ssd_vgg16 | models/ssd/weights/best.pth | Missing |
| retinanet_r50 | models/retinanet/weights/best.pth | Missing |

The default is drone_yolo11n. The drone_yolo11s entry is a COCO alias of yolo11s.pt. The Database1 fine-tuned checkpoint is an experiment artifact and has no inference registry entry. A present file indicates filesystem availability. This inspection did not load checkpoints. The Faster R-CNN, SSD, and RetinaNet wrappers exist under src/detection. Missing configured weights make their registry entries unavailable locally. The shared evaluator explicitly rejects RetinaNet because its post-processing does not decode predictions.

### Environmental operating risk

| Parameter | Weight | Normal band | Moderate outer limits | High outer limits | Critical interpolation or outer limits |
|---|---:|---|---|---|---|
| Temperature (?C) | 0.20 | ?10 to 50 | ?20 to 60 | ?30 to 70 | ?40 to 80 |
| Pressure (hPa) | 0.15 | 800 to 1100 | 700 to 1150 | 600 to 1200 | 500 to 1300 |
| Humidity (%) | 0.15 | 20 to 80 | 10 to 90 | 5 to 95 | 0 to 100 |
| Wind (m/s) | 0.25 | ?5 | ?10 | ?15 | 25 |
| Vibration (g) | 0.25 | ?0.5 | ?1.0 | ?2.0 | 5.0 |

Thresholds come from configs/environmental/sensors.yaml. For wind and vibration, values above the high upper limit are critical and the critical maximum bounds interpolation. For bounded parameters, values strictly outside the critical outer limits are critical, subject to input validation. The gap between high and critical bounds is classified HIGH at score 0.75. Humidity beyond 0?100% is rejected before scoring.

Overall categories use inclusive upper limits 0.25 (NORMAL), 0.50 (MODERATE), 0.75 (HIGH), and 1.00 (CRITICAL). A valid critical parameter overrides the category and is identified in critical_parameters. Missing or invalid readings make the overall numeric score unavailable. The category is also unavailable unless the critical override applies. Environmental Operating Risk is a configurable heuristic. The separate image assessment uses operator context and detection results and does not estimate a threat probability.

### HTTP routes

Prefixes are registered in src/api/main.py at lines 75?81. The following paths and methods come from route decorators.


**src/api/routes/health.py**

- GET /api/v1/health ? line 18
- GET /api/v1/health/detailed ? line 28
- GET /api/v1/health/ready ? line 67
- GET /api/v1/health/live ? line 77

**src/api/routes/detection.py**

- GET /api/v1/detect/models ? line 114
- POST /api/v1/detect/models/{model_id}/select ? line 139
- POST /api/v1/detect/image ? line 169
- POST /api/v1/detect/frame ? line 273
- POST /api/v1/detect/video ? line 322
- GET /api/v1/detect/video/{job_id}/annotated ? line 610
- GET /api/v1/detect/video/{job_id}/preview ? line 618
- GET /api/v1/detect/results/{result_key} ? line 627
- POST /api/v1/detect/benchmark ? line 688

**src/api/routes/models.py**

- GET /api/v1/models ? line 44
- GET /api/v1/models/{model_id} ? line 67
- GET /api/v1/models/types/available ? line 95
- POST /api/v1/models/compare/benchmark ? line 103
- POST /api/v1/models/{model_id}/benchmark ? line 172

**src/api/routes/environmental.py**

- GET /api/v1/environmental/current ? line 42
- GET /api/v1/environmental/history ? line 68
- GET /api/v1/environmental/stats ? line 105
- POST /api/v1/environmental/calibrate ? line 166
- GET /api/v1/environmental/status ? line 179

**src/api/routes/risk.py**

- GET /api/v1/risk/current ? line 46
- GET /api/v1/risk/history ? line 60
- GET /api/v1/risk/stats ? line 104
- GET /api/v1/risk/recommendations ? line 155
- GET /api/v1/risk/thresholds ? line 183

**src/api/routes/image_assessment.py**

- POST /api/v1/image-assessment/image ? line 32

**src/api/routes/comparison.py**

- POST /api/v1/comparison/run ? line 68
- GET /api/v1/comparison/results/{job_id} ? line 269
- GET /api/v1/comparison/history ? line 313
- GET /api/v1/comparison/metrics/{comparison_id} ? line 346

The application object also declares GET /, GET /docs, and GET /redoc in src/api/main.py. FastAPI provides the OpenAPI schema. For video polling, the frontend uses GET /api/v1/detect/results/{result_key} with include_results=False. The literal result key latest supports recent records and an optional job_id filter.

### SQLite schema and workflow

The database path is data/drone_detection.db (configs/main.yaml, lines 26?28). DatabaseManager resolves a relative path against the project root. The ORM schema is defined in src/utils/database.py. The names below describe the implemented schema rather than measured row counts.

| Table | Representative fields |
|---|---|
| detections | id, timestamp, media_type, source_path, frame_number, model_id, model_type, num_detections, max_confidence, avg_confidence, inference_time_ms |
| bounding_boxes | detection_id, class_id, class_name, confidence, x_center, y_center, width, height, x_min, y_min, x_max, y_max |
| environmental_readings | timestamp, temperature_c, pressure_hpa, humidity_percent, wind_speed_ms, vibration_g, risk_score, risk_level, raw_data |
| model_performance | model identity and recorded performance measurements |
| model_comparisons | comparison identity, model IDs, dataset, status, and results |
| model_metrics | model and dataset evaluation metrics |
| training_runs | training run identity, model and dataset configuration, status, and outcome |

The FastAPI lifespan initializes tables. File-backed SQLite uses normal SQLAlchemy pooling with check_same_thread disabled. StaticPool is reserved for in-memory SQLite. The dependency-style session commits on successful completion, rolls back on an exception, and closes in finally. A video worker explicitly flushes its parent detection row, adds the associated bounding boxes, commits each analyzed frame, and closes that session. The sensor manager evaluates readings before persisting them in _store_in_database at src/environmental/sensors/sensor_manager.py:269.

Video uploads are saved under data/temp with a UUID filename. FastAPI BackgroundTasks dispatches a callback that uses anyio.to_thread.run_sync with a capacity limiter of one per process. The module dictionary and lock hold queued, running, completed, or failed state. Progress and temporary previews live in process memory. Detection rows persist in SQLite, and completed annotated files are served separately. Empty detection rows can be stored, while recent-event queries filter to rows with detections.


### Evaluation and automated checks

| Area | Source and entry point |
|---|---|
| Shared labelled evaluation | src/detection/evaluation.py:11, evaluate_checkpoint. Checks COCO image dimensions and class mapping, runs local inference, scores original-image coordinates with pycocotools. |
| Evaluation CLI | scripts/evaluation/evaluate_model.py:15, parse_args; :75, main. |
| Comparison CLI | scripts/evaluation/compare_models.py:70, main. |
| CPU benchmarking | scripts/inference/benchmark.py:58, get_device; :114, benchmark_model; :212, main. Speed tests and labelled accuracy measurements answer different questions. |
| Saved matched DUT evaluation | results/dut_nano_comparison_20261124_144643/evaluate.py and comparison.json. These artifacts document the two checkpoints and the settings used. |

The automated tests below were identified statically. No test pass status is asserted by this inspection.


- tests/test_comparison_results.py ? test_legacy_metrics_hidden_without_mutation (line 34), test_all_failed_and_partial_persist_correctly (line 43).

- tests/test_environmental_risk.py ? test_categories (line 7), test_missing_and_invalid (line 23).

- tests/test_environmental_risk_persistence.py ? test_sample_temperature_provenance_and_history (line 25), test_missing_ambient_temperature_does_not_use_imu_temperature (line 52).

- tests/test_image_assessment.py ? test_partial_context_stays_insufficient (line 24), test_review_is_based_on_context (line 30), test_no_detection_or_unsupported_model_stays_insufficient (line 37), test_invalid_confidence_rejected (line 43).

- tests/test_model_evaluation.py ? test_original_coco_coordinates_and_class_mapping (line 16).

- tests/test_video_responsiveness.py ? test_health_and_progress_respond_while_video_worker_is_busy (line 21), test_other_session_close_does_not_rollback_video_write (line 70), test_recent_events_exclude_empty_frames_and_filter_persisted_job (line 88), test_annotations_draw_actual_boxes_and_leave_empty_frame_unchanged (line 107).

## Implementation limits

- Video job progress resets when the API process restarts, and its limiter and state are per process. SQLite detections and completed MP4 artifacts use separate persistence.
- Video decoding and annotation depend on usable source timestamps, OpenCV, and FFmpeg/FFprobe on PATH. The encoder uses libx264 and the fsync filter. Sampled frames drive inference counts. There is no unique-drone tracking.
- Physical sensor data depends on backend configuration and hardware availability. Simulated sensor provenance is displayed by the frontend. The environmental score does not prove high-altitude reliability or scientific risk validation.
- General-purpose COCO weights and the COCO alias have no verified drone-specific training. The presence of wrapper code does not establish that a model can be run with its configured weights.
- Accuracy findings are specific to their dataset and evaluation settings. Database1 validation and DUT test metrics have different provenance.

## Source files to share for more context

- configs/main.yaml, configs/model/yolo.yaml, and configs/environmental/sensors.yaml for configuration.
- src/detection/base.py and src/detection/yolo_detector.py for model factory and result data structures.
- src/api/main.py, src/api/dependencies.py, src/api/routes/detection.py, and src/api/routes/comparison.py for request and job handling.
- src/utils/database.py, src/environmental/risk/risk_calculator.py, src/environmental/sensors/sensor_manager.py, and src/api/routes/risk.py for persistence and risk provenance.
- src/streamlit_app/main.py, src/streamlit_app/components/sidebar.py, and src/streamlit_app/pages/detection.py for frontend routing and controls.
- src/detection/evaluation.py, scripts/evaluation/evaluate_model.py, scripts/evaluation/compare_models.py, scripts/inference/benchmark.py, and the six test files listed above for measurement and regression context.


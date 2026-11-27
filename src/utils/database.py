"""
Database models and session management for the Anti-Drone Detection System.
Uses SQLAlchemy 2.0 with async support.
"""
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Generator
from enum import Enum as PyEnum

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime,
    ForeignKey, Text, Boolean, Index, Enum as SQLEnum
)
from sqlalchemy.orm import (
    declarative_base, sessionmaker, Session, relationship,
    declared_attr
)
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

from src.utils.config import get_config


Base = declarative_base()


class DetectionStatus(PyEnum):
    """Status of a detection event."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RiskLevel(PyEnum):
    """Environmental risk levels."""
    NORMAL = "NORMAL"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ModelType(PyEnum):
    """Supported model types."""
    YOLO = "yolo"
    FASTER_RCNN = "faster_rcnn"
    SSD = "ssd"
    RETINANET = "retinanet"


class MediaType(PyEnum):
    """Input media types."""
    IMAGE = "image"
    VIDEO = "video"
    STREAM = "stream"


class Detection(Base):
    """Detection event record."""
    __tablename__ = 'detections'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Input info
    media_type = Column(
        SQLEnum(MediaType, values_callable=lambda enum_type: [member.value for member in enum_type]),
        nullable=False,
    )
    source_path = Column(String(500), nullable=True)
    frame_number = Column(Integer, nullable=True)

    # Model info
    model_id = Column(String(50), nullable=False, index=True)
    model_type = Column(
        SQLEnum(ModelType, values_callable=lambda enum_type: [member.value for member in enum_type]),
        nullable=False,
    )

    # Detection results
    num_detections = Column(Integer, default=0)
    max_confidence = Column(Float, nullable=True)
    avg_confidence = Column(Float, nullable=True)
    inference_time_ms = Column(Float, nullable=True)

    # Status
    status = Column(SQLEnum(DetectionStatus), default=DetectionStatus.COMPLETED)
    error_message = Column(Text, nullable=True)

    # Environmental context (foreign key to environmental_reading)
    environmental_reading_id = Column(Integer, ForeignKey('environmental_readings.id'), nullable=True)

    # Relationships
    environmental_reading = relationship("EnvironmentalReading", back_populates="detections")
    bounding_boxes = relationship("BoundingBox", back_populates="detection", cascade="all, delete-orphan")

    # Indexes
    __table_args__ = (
        Index('ix_detections_timestamp_model', 'timestamp', 'model_id'),
        Index('ix_detections_status', 'status'),
    )


class BoundingBox(Base):
    """Individual bounding box detection."""
    __tablename__ = 'bounding_boxes'

    id = Column(Integer, primary_key=True, autoincrement=True)
    detection_id = Column(Integer, ForeignKey('detections.id', ondelete='CASCADE'), nullable=False, index=True)

    # Box coordinates (normalized 0-1)
    x_center = Column(Float, nullable=False)
    y_center = Column(Float, nullable=False)
    width = Column(Float, nullable=False)
    height = Column(Float, nullable=False)

    # Alternative: absolute pixel coordinates
    x_min = Column(Integer, nullable=True)
    y_min = Column(Integer, nullable=True)
    x_max = Column(Integer, nullable=True)
    y_max = Column(Integer, nullable=True)

    # Classification
    class_id = Column(Integer, nullable=False)
    class_name = Column(String(100), nullable=False)
    confidence = Column(Float, nullable=False)

    # Relationship
    detection = relationship("Detection", back_populates="bounding_boxes")


class EnvironmentalReading(Base):
    """Environmental sensor reading."""
    __tablename__ = 'environmental_readings'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Sensor readings
    temperature_c = Column(Float, nullable=True)
    pressure_hpa = Column(Float, nullable=True)
    humidity_percent = Column(Float, nullable=True)
    wind_speed_ms = Column(Float, nullable=True)
    vibration_g = Column(Float, nullable=True)

    # Risk assessment
    risk_score = Column(Float, nullable=True)
    risk_level = Column(SQLEnum(RiskLevel), nullable=True, index=True)

    # Raw sensor data (JSON)
    raw_data = Column(Text, nullable=True)

    # Relationships
    detections = relationship("Detection", back_populates="environmental_reading")

    # Indexes
    __table_args__ = (
        Index('ix_env_readings_timestamp_risk', 'timestamp', 'risk_level'),
    )


class ModelPerformance(Base):
    """Model performance metrics from evaluation runs."""
    __tablename__ = 'model_performance'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)

    model_id = Column(String(50), nullable=False, index=True)
    model_type = Column(
        SQLEnum(ModelType, values_callable=lambda enum_type: [member.value for member in enum_type]),
        nullable=False,
    )

    # Dataset info
    dataset_name = Column(String(100), nullable=False)
    dataset_split = Column(String(20), nullable=False)  # train, val, test
    num_images = Column(Integer, nullable=False)

    # Metrics
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    mAP50 = Column(Float, nullable=True)
    mAP50_95 = Column(Float, nullable=True)

    # Performance
    avg_inference_time_ms = Column(Float, nullable=True)
    fps = Column(Float, nullable=True)
    model_size_mb = Column(Float, nullable=True)

    # Configuration snapshot
    config_snapshot = Column(Text, nullable=True)  # JSON

    # Indexes
    __table_args__ = (
        Index('ix_model_perf_model_dataset', 'model_id', 'dataset_name'),
    )


class ModelComparison(Base):
    """Model comparison job and its serialized results."""
    __tablename__ = 'model_comparisons'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    job_name = Column(String(100), nullable=False, index=True)
    dataset_name = Column(String(100), nullable=False)
    models_json = Column(Text, nullable=False)
    status = Column(String(20), default='PENDING', nullable=False)
    results_json = Column(Text, nullable=True)
    best_model_id = Column(String(50), nullable=True)


class ModelMetrics(Base):
    """Per-model metrics recorded by a comparison job."""
    __tablename__ = 'model_metrics'

    id = Column(Integer, primary_key=True, autoincrement=True)
    comparison_id = Column(
        Integer, ForeignKey('model_comparisons.id', ondelete='CASCADE'),
        nullable=False, index=True,
    )
    model_id = Column(String(50), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    mAP50 = Column(Float, nullable=True)
    mAP50_95 = Column(Float, nullable=True)
    inference_time_ms = Column(Float, nullable=True)
    fps = Column(Float, nullable=True)
    parameters = Column(Integer, nullable=True)
    model_size_mb = Column(Float, nullable=True)


class TrainingRun(Base):
    """Training run record."""
    __tablename__ = 'training_runs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)

    model_id = Column(String(50), nullable=False, index=True)
    model_type = Column(
        SQLEnum(ModelType, values_callable=lambda enum_type: [member.value for member in enum_type]),
        nullable=False,
    )

    # Training config
    epochs = Column(Integer, nullable=False)
    batch_size = Column(Integer, nullable=False)
    learning_rate = Column(Float, nullable=False)
    imgsz = Column(Integer, nullable=False)
    device = Column(String(20), nullable=False)

    # Dataset
    train_dataset = Column(String(100), nullable=False)
    val_dataset = Column(String(100), nullable=True)
    num_train_images = Column(Integer, nullable=False)
    num_val_images = Column(Integer, nullable=True)

    # Results
    best_epoch = Column(Integer, nullable=True)
    best_metric = Column(Float, nullable=True)
    final_train_loss = Column(Float, nullable=True)
    final_val_loss = Column(Float, nullable=True)
    final_mAP50 = Column(Float, nullable=True)
    final_mAP50_95 = Column(Float, nullable=True)

    # Artifacts
    weights_path = Column(String(500), nullable=True)
    logs_path = Column(String(500), nullable=True)

    # Status
    status = Column(String(20), default='completed')  # running, completed, failed, stopped
    error_message = Column(Text, nullable=True)

    # Config snapshot
    config_snapshot = Column(Text, nullable=True)  # JSON

    # Indexes
    __table_args__ = (
        Index('ix_training_runs_model_timestamp', 'model_id', 'timestamp'),
    )


class DatabaseManager:
    """Database connection and session management."""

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

    def create_tables(self) -> None:
        """Create all tables."""
        Base.metadata.create_all(bind=self.engine)

    def drop_tables(self) -> None:
        """Drop all tables."""
        Base.metadata.drop_all(bind=self.engine)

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


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Get the global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def init_database() -> None:
    """Initialize database tables."""
    db_manager = get_db_manager()
    db_manager.create_tables()
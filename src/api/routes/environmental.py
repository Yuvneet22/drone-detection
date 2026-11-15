"""
Environmental monitoring API endpoints.
"""
from typing import Optional, List
from datetime import datetime, timedelta

from fastapi import APIRouter, Query, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import desc, func

from src.api.dependencies import get_database
from src.environmental.sensors.sensor_manager import get_sensor_manager
from src.utils.database import EnvironmentalReading
from src.utils.logging import get_logger


logger = get_logger(__name__)

router = APIRouter()


class SensorReadingResponse(BaseModel):
    """Response for current sensor readings."""
    timestamp: float
    datetime: str
    temperature_c: Optional[float] = None
    pressure_hpa: Optional[float] = None
    humidity_percent: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    vibration_g: Optional[float] = None
    sensor_status: dict


class EnvironmentalHistoryResponse(BaseModel):
    """Response for environmental history."""
    readings: List[dict]
    count: int
    time_range: dict


@router.get("/current", response_model=SensorReadingResponse)
async def get_current_readings():
    """Get current environmental sensor readings."""
    sensor_manager = get_sensor_manager()
    data = sensor_manager.get_latest()

    if data is None:
        # Return empty reading if no data yet
        return SensorReadingResponse(
            timestamp=0,
            datetime="",
            sensor_status=sensor_manager.get_sensor_status(),
        )

    return SensorReadingResponse(
        timestamp=data.timestamp,
        datetime=data.datetime,
        temperature_c=data.bme280.temperature_c if data.bme280 else None,
        pressure_hpa=data.bme280.pressure_hpa if data.bme280 else None,
        humidity_percent=data.bme280.humidity_percent if data.bme280 else None,
        wind_speed_ms=data.anemometer.wind_speed_ms if data.anemometer else None,
        vibration_g=data.mpu6050.vibration_magnitude if data.mpu6050 else None,
        sensor_status=sensor_manager.get_sensor_status(),
    )


@router.get("/history", response_model=EnvironmentalHistoryResponse)
async def get_environmental_history(
    hours: int = Query(24, ge=1, le=720, description="Hours of history to retrieve"),
    limit: int = Query(1000, ge=1, le=10000, description="Maximum number of readings"),
    db: Session = Depends(get_database),
):
    """Get historical environmental readings."""
    since = datetime.utcnow() - timedelta(hours=hours)

    readings = db.query(EnvironmentalReading).filter(
        EnvironmentalReading.timestamp >= since
    ).order_by(desc(EnvironmentalReading.timestamp)).limit(limit).all()

    results = []
    for r in readings:
        results.append({
            "timestamp": r.timestamp.timestamp(),
            "datetime": r.timestamp.isoformat(),
            "temperature_c": r.temperature_c,
            "pressure_hpa": r.pressure_hpa,
            "humidity_percent": r.humidity_percent,
            "wind_speed_ms": r.wind_speed_ms,
            "vibration_g": r.vibration_g,
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
        })

    return EnvironmentalHistoryResponse(
        readings=results,
        count=len(results),
        time_range={
            "start": since.isoformat(),
            "end": datetime.utcnow().isoformat(),
        }
    )


@router.get("/stats")
async def get_environmental_stats(
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_database),
):
    """Get statistical summary of environmental readings."""
    since = datetime.utcnow() - timedelta(hours=hours)

    stats = db.query(
        func.avg(EnvironmentalReading.temperature_c).label('avg_temp'),
        func.min(EnvironmentalReading.temperature_c).label('min_temp'),
        func.max(EnvironmentalReading.temperature_c).label('max_temp'),
        func.avg(EnvironmentalReading.pressure_hpa).label('avg_pressure'),
        func.min(EnvironmentalReading.pressure_hpa).label('min_pressure'),
        func.max(EnvironmentalReading.pressure_hpa).label('max_pressure'),
        func.avg(EnvironmentalReading.humidity_percent).label('avg_humidity'),
        func.min(EnvironmentalReading.humidity_percent).label('min_humidity'),
        func.max(EnvironmentalReading.humidity_percent).label('max_humidity'),
        func.avg(EnvironmentalReading.wind_speed_ms).label('avg_wind'),
        func.max(EnvironmentalReading.wind_speed_ms).label('max_wind'),
        func.avg(EnvironmentalReading.vibration_g).label('avg_vibration'),
        func.max(EnvironmentalReading.vibration_g).label('max_vibration'),
        func.count(EnvironmentalReading.id).label('count'),
    ).filter(EnvironmentalReading.timestamp >= since).first()

    if stats.count == 0:
        raise HTTPException(status_code=404, detail="No data available for the specified time range")

    return {
        "time_range": {
            "start": since.isoformat(),
            "end": datetime.utcnow().isoformat(),
            "hours": hours,
        },
        "count": stats.count,
        "temperature_c": {
            "avg": round(stats.avg_temp, 2) if stats.avg_temp else None,
            "min": round(stats.min_temp, 2) if stats.min_temp else None,
            "max": round(stats.max_temp, 2) if stats.max_temp else None,
        },
        "pressure_hpa": {
            "avg": round(stats.avg_pressure, 2) if stats.avg_pressure else None,
            "min": round(stats.min_pressure, 2) if stats.min_pressure else None,
            "max": round(stats.max_pressure, 2) if stats.max_pressure else None,
        },
        "humidity_percent": {
            "avg": round(stats.avg_humidity, 2) if stats.avg_humidity else None,
            "min": round(stats.min_humidity, 2) if stats.min_humidity else None,
            "max": round(stats.max_humidity, 2) if stats.max_humidity else None,
        },
        "wind_speed_ms": {
            "avg": round(stats.avg_wind, 2) if stats.avg_wind else None,
            "max": round(stats.max_wind, 2) if stats.max_wind else None,
        },
        "vibration_g": {
            "avg": round(stats.avg_vibration, 4) if stats.avg_vibration else None,
            "max": round(stats.max_vibration, 4) if stats.max_vibration else None,
        },
    }


@router.post("/calibrate")
async def calibrate_sensors():
    """Calibrate all environmental sensors."""
    sensor_manager = get_sensor_manager()
    results = sensor_manager.calibrate_all()

    return {
        "status": "completed",
        "results": results,
        "message": "Sensor calibration completed",
    }


@router.get("/status")
async def get_sensor_status():
    """Get status of all sensors."""
    sensor_manager = get_sensor_manager()
    return sensor_manager.get_sensor_status()
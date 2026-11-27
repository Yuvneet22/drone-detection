"""
Risk assessment API endpoints.
"""
import json
from typing import Optional, List
from datetime import datetime, timedelta

from fastapi import APIRouter, Query, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import desc, func, or_

from src.api.dependencies import get_database
from src.environmental.sensors.sensor_manager import get_sensor_manager
from src.environmental.risk.risk_calculator import create_risk_calculator, RiskAssessment, RiskLevel
from src.utils.database import EnvironmentalReading
from src.utils.logging import get_logger
from src.utils.config import get_config


logger = get_logger(__name__)

router = APIRouter()


class RiskAssessmentResponse(BaseModel):
    """Response for risk assessment."""
    overall_score: Optional[float]
    overall_level: Optional[str]
    parameter_scores: List[dict]
    weights: dict
    timestamp: float
    recommendations: List[str]
    unavailable_parameters: List[str]
    critical_parameters: List[str]
    sensor_sources: dict[str, str]


class RiskHistoryResponse(BaseModel):
    """Response for risk assessment history."""
    assessments: List[dict]
    count: int
    time_range: dict


@router.get("/current", response_model=RiskAssessmentResponse)
async def get_current_risk():
    """Get current environmental risk assessment."""
    sensor_manager = get_sensor_manager()
    data = sensor_manager.get_latest()

    assessment = data.assessment if data and data.assessment else create_risk_calculator().assess_from_data(
        data.to_dict() if data else {}
    )
    return RiskAssessmentResponse(
        **assessment.to_dict(), sensor_sources=data.sensor_sources if data else {}
    )


@router.get("/history", response_model=RiskHistoryResponse)
async def get_risk_history(
    hours: int = Query(24, ge=1, le=720),
    limit: int = Query(1000, ge=1, le=10000),
    db: Session = Depends(get_database),
):
    """Get historical risk assessments from database."""
    since = datetime.now() - timedelta(hours=hours)

    readings = db.query(EnvironmentalReading).filter(
        EnvironmentalReading.timestamp >= since,
        or_(EnvironmentalReading.risk_score.isnot(None), EnvironmentalReading.risk_level.isnot(None))
    ).order_by(desc(EnvironmentalReading.timestamp)).limit(limit).all()

    results = []
    for r in readings:
        try:
            raw_data = json.loads(r.raw_data) if r.raw_data else {}
        except ValueError:
            raw_data = {}
        sources = raw_data.get("sensor_sources") if isinstance(raw_data, dict) else None
        results.append({
            "sensor_sources": sources if isinstance(sources, dict) else {},
            "timestamp": r.timestamp.timestamp(),
            "datetime": r.timestamp.isoformat(),
            "risk_score": r.risk_score,
            "risk_level": r.risk_level.value if r.risk_level else None,
            "temperature_c": r.temperature_c,
            "pressure_hpa": r.pressure_hpa,
            "humidity_percent": r.humidity_percent,
            "wind_speed_ms": r.wind_speed_ms,
            "vibration_g": r.vibration_g,
        })

    return RiskHistoryResponse(
        assessments=results,
        count=len(results),
        time_range={
            "start": since.isoformat(),
            "end": datetime.now().isoformat(),
        }
    )


@router.get("/stats")
async def get_risk_stats(
    hours: int = Query(24, ge=1, le=720),
    db: Session = Depends(get_database),
):
    """Get risk level distribution statistics."""
    since = datetime.now() - timedelta(hours=hours)

    # Count by risk level
    level_counts = db.query(
        EnvironmentalReading.risk_level,
        func.count(EnvironmentalReading.id).label('count')
    ).filter(
        EnvironmentalReading.timestamp >= since,
        EnvironmentalReading.risk_level.isnot(None)
    ).group_by(EnvironmentalReading.risk_level).all()

    # Average risk score
    avg_score = db.query(func.avg(EnvironmentalReading.risk_score)).filter(
        EnvironmentalReading.timestamp >= since,
        EnvironmentalReading.risk_score.isnot(None)
    ).scalar()

    distribution = {}
    total = 0
    for level, count in level_counts:
        distribution[level] = count
        total += count

    # Calculate percentages
    percentages = {}
    for level, count in distribution.items():
        percentages[level] = round((count / total * 100) if total > 0 else 0, 1)

    # Determine current dominant risk level
    current_level = max(distribution, key=distribution.get) if distribution else "NORMAL"

    return {
        "time_range": {
            "start": since.isoformat(),
            "end": datetime.now().isoformat(),
            "hours": hours,
        },
        "total_assessments": total,
        "average_risk_score": round(avg_score, 4) if avg_score is not None else None,
        "current_dominant_level": current_level,
        "distribution": distribution,
        "percentages": percentages,
    }


@router.get("/recommendations")
async def get_safety_recommendations():
    """Get safety recommendations for current risk level."""
    sensor_manager = get_sensor_manager()
    data = sensor_manager.get_latest()

    assessment = data.assessment if data and data.assessment else create_risk_calculator().assess_from_data(
        data.to_dict() if data else {}
    )

    return {
        "risk_level": assessment.overall_level.value if assessment.overall_level else None,
        "risk_score": assessment.overall_score,
        "recommendations": assessment.recommendations,
        "critical_parameters": assessment.critical_parameters,
        "unavailable_parameters": assessment.unavailable_parameters,
        "parameter_breakdown": [
            {
                "parameter": ps.parameter,
                "value": ps.value,
                "score": ps.score,
                "level": ps.level.value,
            }
            for ps in assessment.parameter_scores
        ],
    }


@router.get("/thresholds")
async def get_risk_thresholds():
    """Get current risk assessment thresholds."""
    config = get_config()
    sensors_config = config.load_config("sensors.yaml", "environmental")

    return {
        "thresholds": sensors_config.get('risk_thresholds', {}),
        "weights": sensors_config.get('risk_weights', {}),
        "levels": sensors_config.get('risk_levels', []),
    }
"""Image-based operator review, independent of environmental risk."""
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()
DRONE_MODEL_ID = "drone_yolo11n"


class DetectionEvidence(BaseModel):
    class_name: str = Field(max_length=80)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class ImageAssessmentRequest(BaseModel):
    model_id: str = Field(max_length=80)
    detections: list[DetectionEvidence] = Field(max_length=1000)
    restricted_area: Literal["unknown", "restricted", "unrestricted"] = "unknown"
    authorization: Literal["unknown", "authorized", "unauthorized"] = "unknown"


class ImageAssessmentResponse(BaseModel):
    status: Literal["Insufficient Information", "Operator Review Required", "No Conflict Reported"]
    reason: str
    drone_count: int
    highest_detection_confidence: Annotated[float, Field(ge=0, le=1)] | None
    factors: dict[str, str]
    limitations: list[str]


@router.post("/image", response_model=ImageAssessmentResponse)
def assess_image(request: ImageAssessmentRequest):
    """Summarize image evidence and operator-reported context without inferring intent."""
    supported = request.model_id == DRONE_MODEL_ID
    drones = [d.confidence for d in request.detections if d.class_name.strip().casefold() == "drone"] if supported else []
    status = "Insufficient Information"
    if not supported:
        reason = "Run image detection with Drone YOLO11 Nano to obtain supported evidence."
    elif not drones:
        reason = "This image result contains no drone-class prediction. A missed drone is still possible."
    elif request.restricted_area == "unknown" or request.authorization == "unknown":
        reason = "Restricted-area status and authorization are both required for a contextual review."
    elif request.authorization == "unauthorized":
        status = "Operator Review Required"
        reason = (
            "The operator reported a restricted area and no authorization. Verify both reports."
            if request.restricted_area == "restricted"
            else "The operator reported no authorization. Verify whether authorization is needed at this location."
        )
    else:
        status = "No Conflict Reported"
        reason = "The operator reported valid authorization for this observation. Verify that it applies to the location and time."

    return ImageAssessmentResponse(
        status=status,
        reason=reason,
        drone_count=len(drones),
        highest_detection_confidence=max(drones, default=None),
        factors={
            "Model": request.model_id,
            "Restricted-area status (operator report)": request.restricted_area.title(),
            "Authorization (operator report)": request.authorization.title(),
        },
        limitations=[
            "Detection confidence is the model's confidence in a class prediction. Threat probability is not calculated.",
            "A single image cannot establish distance, altitude, intent, or whether an authorization applies.",
            "The detection result and operator context are supplied by the client and are not independently verified by this endpoint.",
        ],
    )

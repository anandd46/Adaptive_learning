"""
ML API endpoints — Phase 4.

GET  /api/v1/ml/models                      — List available trained models (teacher/admin)
GET  /api/v1/ml/students/me/predictions     — My predictions (student)
POST /api/v1/ml/students/me/predict         — Run prediction for current student (student)
GET  /api/v1/ml/teacher/students/{id}/predictions — Student's predictions (teacher)

Authentication and authorization:
  - Students: access ONLY their own predictions.
  - Teachers: access any student's predictions.
  - Model training is triggered via the management script / notebook (not API).
  - Model files are never served directly through the API.
"""
from __future__ import annotations

import logging
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import ForbiddenException, NotFoundException
from app.dependencies import get_current_user, require_student, require_teacher
from app.ml.ednet_prediction import get_ednet_model_status, predict_ednet_next_correctness
from app.ml.persistence import list_saved_models, model_exists
from app.ml.prediction import PredictionResult, persist_prediction, predict_for_student_topic
from app.models.models import ModelPrediction, Student, User
from app.repositories import student_repository
from app.schemas.common import SuccessResponse
from app.schemas.ml import (
    EdNetModelStatusResponse,
    EdNetPredictionRequest,
    EdNetPredictionResponse,
    ModelInfoResponse,
    ModelStatusResponse,
    PredictionRequest,
    PredictionResponse,
    StoredPredictionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ml", tags=["Machine Learning (Phase 4)"])


# ─── Model Status ─────────────────────────────────────────────────────────────

@router.get(
    "/models",
    response_model=SuccessResponse[ModelStatusResponse],
    summary="List available trained ML models",
)
def get_model_status(
    current_user: Annotated[User, Depends(require_teacher)],
) -> dict[str, Any]:
    """
    Return a list of all trained and saved ML model artifacts.
    Teacher or admin access only.
    """
    saved = list_saved_models()
    models = [
        ModelInfoResponse(
            task=m.get("task", ""),
            model_name=m.get("model_name", ""),
            model_version=m.get("model_version", ""),
            saved_at=m.get("saved_at"),
            n_features=m.get("n_features"),
            eval_metrics_summary=m.get("eval_metrics_summary", {}),
            deprecated=m.get("deprecated", False),
            status=m.get("status", "ACTIVE"),
            deprecation_reason=m.get("deprecation_reason"),
        )
        for m in saved
    ]
    return {
        "success": True,
        "data": ModelStatusResponse(
            available_models=models,
            total_count=len(models),
        ),
    }


# ─── Student: Run Prediction ───────────────────────────────────────────────────

@router.post(
    "/students/me/predict",
    response_model=SuccessResponse[PredictionResponse],
    summary="Run an ML prediction for the current student",
)
def run_my_prediction(
    body: PredictionRequest,
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, Any]:
    """
    Run an ML model prediction for the authenticated student on a given topic.

    The prediction is also persisted to the ModelPrediction table.

    IMPORTANT: The returned class_probabilities are RAW model probabilities.
    They are NOT calibrated confidence scores.
    """
    student = student_repository.get_student_by_user_id(db, current_user.id)
    if not student:
        raise NotFoundException("Student profile")

    if not model_exists(body.task, body.model_name):
        raise HTTPException(
            status_code=status.HTTP_424_FAILED_DEPENDENCY,
            detail=(
                f"No trained model found for task={body.task!r} "
                f"model={body.model_name!r}. "
                "Train the model first via the ML training script."
            ),
        )

    try:
        result: PredictionResult = predict_for_student_topic(
            db=db,
            student_id=student.id,
            topic_id=body.topic_id,
            task=body.task,
            model_name=body.model_name,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    # Persist to DB
    try:
        persist_prediction(db, result)
    except Exception as exc:
        logger.warning("Failed to persist prediction: %s", exc)

    return {
        "success": True,
        "data": PredictionResponse(
            model_name=result.model_name,
            model_version=result.model_version,
            task=result.task,
            student_id=uuid.UUID(result.student_id),
            topic_id=uuid.UUID(result.topic_id),
            predicted_class=result.predicted_class,
            class_probabilities=result.class_probabilities,
            prediction_score=result.prediction_score,
            feature_values=result.feature_values,
            predicted_at=result.predicted_at,
            disclaimer=result.disclaimer,
        ),
    }


# ─── Student: My Predictions ───────────────────────────────────────────────────

@router.get(
    "/students/me/predictions",
    response_model=SuccessResponse[list[StoredPredictionResponse]],
    summary="Get my stored ML predictions",
)
def get_my_predictions(
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, Any]:
    """Return all stored ML predictions for the authenticated student."""
    student = student_repository.get_student_by_user_id(db, current_user.id)
    if not student:
        raise NotFoundException("Student profile")

    predictions = (
        db.query(ModelPrediction)
        .filter(ModelPrediction.student_id == student.id)
        .order_by(ModelPrediction.predicted_at.desc())
        .limit(100)
        .all()
    )

    return {
        "success": True,
        "data": [StoredPredictionResponse.model_validate(p) for p in predictions],
    }


# ─── EdNet-KT1 Domain-Isolated Research Benchmark Endpoints ───────────────────

@router.get(
    "/ednet/status",
    response_model=SuccessResponse[EdNetModelStatusResponse],
    summary="Get EdNet-KT1 domain-isolated benchmark model status",
)
def get_ednet_status(
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return status of the standalone EdNet-KT1 TOEIC English model (no Python overlap)."""
    return {
        "success": True,
        "data": EdNetModelStatusResponse(**get_ednet_model_status()),
    }


@router.post(
    "/ednet/predict",
    response_model=SuccessResponse[EdNetPredictionResponse],
    summary="Run EdNet-KT1 domain-isolated correctness prediction",
)
def predict_ednet(
    body: EdNetPredictionRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """
    Predict next-question correctness probability using the standalone EdNet-KT1 model.
    Strictly isolated from AdaptLearn Python mastery/recommendations and rejects leaky fields.
    """
    try:
        res = predict_ednet_next_correctness(body.model_dump(), model_variant=body.model_variant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    return {
        "success": True,
        "data": EdNetPredictionResponse(**res),
    }


# ─── Teacher: Student Predictions ─────────────────────────────────────────────

@router.get(
    "/teacher/students/{student_id}/predictions",
    response_model=SuccessResponse[list[StoredPredictionResponse]],
    summary="Get ML predictions for a specific student (teacher only)",
)
def get_student_predictions(
    current_user: Annotated[User, Depends(require_teacher)],
    db: Annotated[Session, Depends(get_db)],
    student_id: uuid.UUID = Path(...),
) -> dict[str, Any]:
    """Return stored ML predictions for a specific student. Teacher access only."""
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise NotFoundException("Student profile")

    predictions = (
        db.query(ModelPrediction)
        .filter(ModelPrediction.student_id == student_id)
        .order_by(ModelPrediction.predicted_at.desc())
        .limit(100)
        .all()
    )

    return {
        "success": True,
        "data": [StoredPredictionResponse.model_validate(p) for p in predictions],
    }


# ─── EdNet-KT1 Domain-Isolated Research Benchmark Endpoints ───────────────────

@router.get(
    "/ednet/status",
    response_model=SuccessResponse[EdNetModelStatusResponse],
    summary="Get EdNet-KT1 domain-isolated benchmark model status",
)
def get_ednet_status(
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Return status of the standalone EdNet-KT1 TOEIC English model (no Python overlap)."""
    return {
        "success": True,
        "data": EdNetModelStatusResponse(**get_ednet_model_status()),
    }


@router.post(
    "/ednet/predict",
    response_model=SuccessResponse[EdNetPredictionResponse],
    summary="Run EdNet-KT1 domain-isolated correctness prediction",
)
def predict_ednet(
    body: EdNetPredictionRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """
    Predict next-question correctness probability using the standalone EdNet-KT1 model.
    Strictly isolated from AdaptLearn Python mastery/recommendations and rejects leaky fields.
    """
    try:
        res = predict_ednet_next_correctness(body.model_dump(), model_variant=body.model_variant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    return {
        "success": True,
        "data": EdNetPredictionResponse(**res),
    }

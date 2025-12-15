"""
ML Service Schemas - Government/RegTech Level
Standard output format for all ML responses
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid


# ======================================================
# SIGNALS / EXPLANATION (TEXT-LEVEL)
# ======================================================

class Signal(BaseModel):
    term: str
    weight: float
    position: int
    context: str


class ExplanationDetails(BaseModel):
    critical_terms: List[str] = Field(default_factory=list)
    score_by_segment: Dict[str, float] = Field(default_factory=dict)


# ======================================================
# DATA QUALITY
# ======================================================

class DataQualityInfo(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    usable: bool = True
    issues_found: List[str] = Field(default_factory=list)


# ======================================================
# ENSEMBLE / CALIBRATION
# ======================================================

class EnsembleDetails(BaseModel):
    raw_score: float = Field(..., ge=0.0, le=1.0)
    agreement: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Consenso entre os modelos"
    )
    signals: Dict[str, float] = Field(default_factory=dict)


class CalibrationDetails(BaseModel):
    method: str
    ece: float = Field(..., description="Expected Calibration Error")
    brier_score: float


# ======================================================
# UNCERTAINTY
# ======================================================

class UncertaintyDetails(BaseModel):
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    epistemic: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Incerteza do modelo"
    )
    aleatoric: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Incerteza inerente aos dados"
    )
    abstain: bool = False
    abstain_reason: Optional[str] = None


# ======================================================
# GOVERNANCE FLAGS
# ======================================================

class GovernanceFlags(BaseModel):
    political_risk_detected: bool = False
    is_deepfake: bool = False
    sensitive_content_score: float = 0.0


# ======================================================
# NER (🔥 USADO EM ml.text.ner)
# ======================================================

class NEREntity(BaseModel):
    """
    Named Entity detected in text
    """
    text: str
    label: str
    start: int
    end: int
    confidence: float = Field(..., ge=0.0, le=1.0)


class NERResponse(BaseModel):
    entities: List[NEREntity]
    model_version: str
    model_hash: str
    inference_time: float


# ======================================================
# EXPLAINABILITY (🔥 USADO EM ml.explainability)
# ======================================================

class ExplainabilityOutput(BaseModel):
    critical_terms: List[Dict[str, Any]]
    score_by_segment: List[Dict[str, Any]]
    confidence_by_class: Dict[str, float]


class ExplainResponse(BaseModel):
    text: str
    explainability: ExplainabilityOutput
    model_version: str
    model_hash: str
    inference_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)

# ======================================================
# INPUT SCHEMAS (🔥 CONTRATO ÚNICO DE REQUEST)
# ======================================================

class TextInput(BaseModel):
    """
    Standard text input for ALL ML text routes.
    This schema MUST be used by:
    - /ml/text/risk-evaluate
    - /ml/text/misinformation
    - /ml/text/impersonation
    - /ml/text/defamation
    """

    text: str = Field(
        ...,
        min_length=5,
        max_length=50000,
        description="Text to be analyzed"
    )

    language: str = Field(
        default="pt-br",
        description="ISO language code"
    )

    domain: Optional[str] = Field(
        default=None,
        description="Optional domain hint: political, misinformation, impersonation"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata (request_id, user_id, etc)"
    )

    source_platform: Optional[str] = Field(
        default=None,
        description="Source platform: X, TikTok, Instagram, etc"
    )

    source_url: Optional[str] = Field(
        default=None,
        description="Original content URL"
    )

# ======================================================
# EXPLAINABILITY SCHEMAS (🔥 O QUE FALTAVA)
# ======================================================

class ExplainRequest(BaseModel):
    """
    Request schema for model explainability
    Used by /ml/explain endpoints
    """

    scan_id: Optional[str] = Field(
        default=None,
        description="Scan ID returned by a previous prediction"
    )

    text: Optional[str] = Field(
        default=None,
        description="Raw text to explain (if scan_id is not provided)"
    )

    max_terms: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of explanation terms"
    )

    method: str = Field(
        default="shap",
        description="Explanation method: shap, lime, integrated_gradients"
    )


class ExplainabilityOutput(BaseModel):
    """
    Single explanation unit
    """

    term: str
    importance: float
    direction: str  # positive | negative
    position: Optional[int] = None


class ExplainResponse(BaseModel):
    """
    Full explainability response
    """

    scan_id: Optional[str]
    model_version: str
    model_hash: str
    method: str
    explanations: List[ExplainabilityOutput]
    inference_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)

# ======================================================
# MAIN GOVERNMENT RESPONSE (CORE)
# ======================================================

class GovernmentMLResponse(BaseModel):
    """
    Government-level ML Response
    Regulatory / Audit ready
    """

    scan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    prediction: str = Field(
        ...,
        description="HIGH_RISK, MEDIUM_RISK, LOW_RISK, NO_RISK, HUMAN_REVIEW"
    )
    verdict: str = Field(
        ...,
        description="FAKE, REAL, UNVERIFIED, ABSTAIN"
    )

    calibrated_score: float = Field(..., ge=0.0, le=1.0)
    risk_score_percent: float = Field(..., ge=0.0, le=100.0)

    model_version: str
    inference_time_ms: float

    ensemble_details: EnsembleDetails
    calibration_details: CalibrationDetails
    uncertainty_details: UncertaintyDetails
    data_quality: DataQualityInfo
    explanation_details: ExplanationDetails
    governance_flags: GovernanceFlags

    model_hash: str = Field(..., description="Hash do modelo para auditabilidade")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ======================================================
# BACKWARD COMPATIBILITY
# ======================================================

class MLResponse(BaseModel):
    """
    Legacy / simplified response
    """

    score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    signals: List[Signal] = Field(default_factory=list)
    model_version: str
    model_hash: str
    inference_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ======================================================
# GOVERNANCE REPORTS
# ======================================================

class DriftStatus(BaseModel):
    status: str
    psi_score: float
    kl_divergence: float
    last_check: datetime
    drift_detected: bool
    report_version: str
    details: Dict[str, Any]


class BiasReportSummary(BaseModel):
    report_id: str
    model_id: str
    compliant: bool
    fpr_disparity: float
    fnr_disparity: float
    recommendations: List[str]
    timestamp: datetime


class ModelCardSummary(BaseModel):
    model_id: str
    model_name: str
    version: str
    purpose: str
    approval_status: str
    metrics: Dict[str, float]
    limitations: List[str]


class ReleasePolicyResult(BaseModel):
    model_id: str
    version: str
    approved: bool
    gates_passed: int
    gates_failed: int
    requires_signoff: bool
    notes: Optional[str] = None

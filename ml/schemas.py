"""
ML Service Schemas - Government/RegTech Level
Standard output format for all ML responses
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class Signal(BaseModel):
    term: str
    weight: float
    position: int
    context: str


class DataQualityInfo(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    issues: List[str] = Field(default_factory=list)
    usable: bool = True


class CalibrationInfo(BaseModel):
    raw_score: float
    calibrated_score: float
    method: str
    ece: float
    brier_score: float


class UncertaintyInfo(BaseModel):
    total: float
    epistemic: float
    aleatoric: float
    abstain: bool
    abstain_reason: Optional[str] = None


class EnsembleSignals(BaseModel):
    transformer: float = 0.0
    linear: float = 0.0
    rules: float = 0.0


class ExplainabilityOutput(BaseModel):
    critical_terms: List[Dict[str, Any]]
    score_by_segment: List[Dict[str, Any]]
    confidence_by_class: Dict[str, float]


class GovernmentMLResponse(BaseModel):
    """
    Government-level ML Response
    Complete output with all required fields for regulatory compliance
    """
    raw_score: float = Field(..., ge=0.0, le=1.0, description="Raw model score")
    calibrated_score: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence")
    uncertainty: float = Field(..., ge=0.0, le=1.0, description="Total uncertainty")
    agreement: float = Field(..., ge=0.0, le=1.0, description="Ensemble agreement")
    
    prediction: str = Field(..., description="Risk label or HUMAN_REVIEW")
    abstain: bool = Field(default=False, description="Model abstains from prediction")
    
    signals: EnsembleSignals = Field(default_factory=EnsembleSignals)
    detailed_signals: List[Signal] = Field(default_factory=list)
    
    data_quality: DataQualityInfo
    calibration: CalibrationInfo
    uncertainty_details: UncertaintyInfo
    
    model_version: str
    model_hash: str
    inference_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MLResponse(BaseModel):
    """Standard ML Response for backward compatibility"""
    score: float = Field(..., ge=0.0, le=1.0, description="Score between 0 and 1")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence")
    signals: List[Signal] = Field(default_factory=list, description="Detected signals")
    model_version: str = Field(..., description="Model version used")
    model_hash: str = Field(..., description="Model hash for auditability")
    inference_time: float = Field(..., description="Inference time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000, description="Text to analyze")
    language: str = Field(default="pt-br", description="Language code")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional metadata")
    domain: Optional[str] = Field(default=None, description="Domain hint: political, defamation, misinformation, impersonation")


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    model_type: str = Field(default="risk_classifier", description="Model type for explanation")


class ExplainResponse(BaseModel):
    text: str
    explainability: ExplainabilityOutput
    model_version: str
    model_hash: str
    inference_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class NEREntity(BaseModel):
    text: str
    label: str
    start: int
    end: int
    confidence: float


class NERResponse(BaseModel):
    entities: List[NEREntity]
    model_version: str
    model_hash: str
    inference_time: float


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
    notes: str

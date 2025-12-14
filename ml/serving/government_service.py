"""
Government-Level ML Service
Full integration of all compliance components

Features:
- Data Quality Gates (pre-inference)
- Ensemble Inference (multiple models)
- Calibration (Platt/Isotonic)
- Uncertainty Quantification
- Full audit trail
"""
import time
from typing import Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from ml.config import config, circuit_breaker
from ml.core.calibration.calibrator import ModelCalibrator
from ml.core.uncertainty.quantifier import UncertaintyQuantifier
from ml.core.validation.data_quality import DataQualityGate
from ml.core.inference.ensemble import EnsembleInference
from ml.text.classifier import RiskClassifier, DefamationDetector
from ml.text.ner import NamedEntityRecognizer
from ml.explainability.explainer import ModelExplainer
from ml.drift.detector import DriftDetector
from ml.registry.registry import ModelRegistry
from ml.governance.model_cards.cards import ModelCardRegistry
from ml.governance.release_policy.policy import ReleasePolicy
from ml.quality.bias.detector import BiasDetector
from ml.domains.political.classifier import PoliticalRiskClassifier
from ml.domains.misinformation.detector import MisinformationDetector
from ml.domains.impersonation.detector import ImpersonationDetector
from ml.schemas import (
    GovernmentMLResponse, MLResponse, ExplainResponse, NERResponse, 
    DriftStatus, Signal, DataQualityInfo, CalibrationInfo, 
    UncertaintyInfo, EnsembleSignals
)


class GovernmentMLServiceError(Exception):
    """Base exception for Government ML service errors"""
    pass


class DataQualityError(GovernmentMLServiceError):
    """Raised when data quality is insufficient"""
    pass


class TimeoutError(GovernmentMLServiceError):
    """Raised when inference times out"""
    pass


class CircuitBreakerOpenError(GovernmentMLServiceError):
    """Raised when circuit breaker is open"""
    pass


def with_timeout(timeout_seconds: float, func, *args, **kwargs):
    """Execute function with timeout"""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        try:
            return future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            raise TimeoutError(f"Inference timed out after {timeout_seconds}s")


class GovernmentMLService:
    """
    Government/RegTech Level ML Service
    Complete pipeline: Data Quality -> Ensemble -> Calibration -> Uncertainty
    """
    
    RISK_LABELS = {
        "HIGH_RISK": (0.7, 1.0),
        "MEDIUM_RISK": (0.4, 0.7),
        "LOW_RISK": (0.15, 0.4),
        "NO_RISK": (0.0, 0.15)
    }
    
    def __init__(self):
        self.data_quality_gate = DataQualityGate()
        self.ensemble = EnsembleInference()
        self.calibrator = ModelCalibrator()
        self.uncertainty = UncertaintyQuantifier()
        
        self.risk_classifier = RiskClassifier()
        self.defamation_detector = DefamationDetector()
        self.ner = NamedEntityRecognizer()
        self.explainer = ModelExplainer()
        self.drift_detector = DriftDetector()
        
        self.political_classifier = PoliticalRiskClassifier()
        self.misinfo_detector = MisinformationDetector()
        self.impersonation_detector = ImpersonationDetector()
        
        self.registry = ModelRegistry()
        self.model_cards = ModelCardRegistry()
        self.release_policy = ReleasePolicy()
        self.bias_detector = BiasDetector()
    
    def _check_circuit_breaker(self):
        if not circuit_breaker.can_execute():
            raise CircuitBreakerOpenError(
                "Service temporarily unavailable due to high error rate"
            )
    
    def _get_risk_label(self, score: float) -> str:
        for label, (low, high) in self.RISK_LABELS.items():
            if low <= score < high:
                return label
        return "HIGH_RISK" if score >= 0.7 else "NO_RISK"
    
    def evaluate_risk(self, text: str, domain: Optional[str] = None) -> GovernmentMLResponse:
        """
        Full Government-level risk evaluation
        
        Pipeline:
        1. Data Quality Gate
        2. Ensemble Inference
        3. Calibration
        4. Uncertainty Quantification
        5. Audit Logging
        """
        self._check_circuit_breaker()
        start_time = time.time()
        
        try:
            dq_result = with_timeout(
                config.inference_timeout,
                self.data_quality_gate.validate,
                text
            )
            
            if not dq_result.usable:
                issues = [i.code for i in dq_result.issues]
                raise DataQualityError(f"Data quality insufficient: {issues}")
            
            ensemble_result = with_timeout(
                config.inference_timeout,
                self.ensemble.predict,
                text
            )
            
            if domain == "political":
                domain_result = self.political_classifier.classify(text)
            elif domain == "misinformation":
                domain_result = self.misinfo_detector.detect(text)
            elif domain == "impersonation":
                domain_result = self.impersonation_detector.detect(text)
            else:
                domain_result = self.risk_classifier.classify(text)
            
            raw_score = (ensemble_result.raw_score + domain_result.score) / 2
            
            calibration_result = self.calibrator.calibrate(raw_score, method="platt")
            
            uncertainty_result = self.uncertainty.quantify(
                raw_score=calibration_result.calibrated_score,
                confidence=domain_result.confidence,
                ensemble_scores=ensemble_result.signals
            )
            
            prediction = uncertainty_result.prediction
            if uncertainty_result.abstain:
                prediction = "HUMAN_REVIEW"
            
            self.registry.log_inference(
                model_name="government-ensemble-v1",
                model_version="1.0.0",
                model_hash=domain_result.model_hash,
                inference_time=(time.time() - start_time) * 1000,
                input_data=text[:100],
                success=True
            )
            
            circuit_breaker.record_success()
            
            inference_time = (time.time() - start_time) * 1000
            
            return GovernmentMLResponse(
                raw_score=round(raw_score, 4),
                calibrated_score=calibration_result.calibrated_score,
                confidence=round(domain_result.confidence, 4),
                uncertainty=uncertainty_result.uncertainty,
                agreement=ensemble_result.agreement,
                prediction=prediction,
                abstain=uncertainty_result.abstain,
                signals=EnsembleSignals(
                    transformer=ensemble_result.signals.get("transformer", 0.0),
                    linear=ensemble_result.signals.get("linear", 0.0),
                    rules=ensemble_result.signals.get("rules", 0.0)
                ),
                detailed_signals=domain_result.signals,
                data_quality=DataQualityInfo(
                    score=dq_result.data_quality_score,
                    issues=[i.code for i in dq_result.issues],
                    usable=dq_result.usable
                ),
                calibration=CalibrationInfo(
                    raw_score=calibration_result.raw_score,
                    calibrated_score=calibration_result.calibrated_score,
                    method=calibration_result.calibration_method,
                    ece=calibration_result.ece,
                    brier_score=calibration_result.brier_score
                ),
                uncertainty_details=UncertaintyInfo(
                    total=uncertainty_result.uncertainty,
                    epistemic=uncertainty_result.epistemic_uncertainty,
                    aleatoric=uncertainty_result.aleatoric_uncertainty,
                    abstain=uncertainty_result.abstain,
                    abstain_reason=uncertainty_result.abstain_reason
                ),
                model_version="1.0.0",
                model_hash=domain_result.model_hash,
                inference_time=round(inference_time, 2)
            )
            
        except (DataQualityError, TimeoutError):
            circuit_breaker.record_failure()
            raise
        except Exception as e:
            circuit_breaker.record_failure()
            raise GovernmentMLServiceError(f"Evaluation failed: {str(e)}")
    
    def evaluate_defamation(self, text: str) -> GovernmentMLResponse:
        """Specialized defamation evaluation"""
        return self.evaluate_risk(text, domain="defamation")
    
    def evaluate_political(self, text: str) -> GovernmentMLResponse:
        """Specialized political risk evaluation"""
        return self.evaluate_risk(text, domain="political")
    
    def evaluate_misinformation(self, text: str) -> GovernmentMLResponse:
        """Specialized misinformation evaluation"""
        return self.evaluate_risk(text, domain="misinformation")
    
    def evaluate_impersonation(self, text: str) -> GovernmentMLResponse:
        """Specialized impersonation evaluation"""
        return self.evaluate_risk(text, domain="impersonation")
    
    def get_model_cards(self):
        return self.model_cards.list_cards()
    
    def get_release_policy(self):
        return self.release_policy.get_policy_config()
    
    def run_bias_analysis(self, model_id: str):
        return self.bias_detector.analyze(model_id)
    
    def get_drift_status(self) -> DriftStatus:
        return self.drift_detector.get_status()
    
    def get_registry_models(self):
        return self.registry.list_models()
    
    def get_audit_trail(self, limit: int = 100):
        return self.registry.get_audit_trail(limit)

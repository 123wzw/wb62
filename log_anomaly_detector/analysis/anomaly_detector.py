import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from scipy import stats

from ..preprocessing.parser import LogEntry


@dataclass
class AnomalyScore:
    """单条日志的异常分数"""
    entry: LogEntry
    score: float
    is_anomaly: bool
    method: str
    contributing_factors: List[str] = field(default_factory=list)
    severity: float = 0.0
    z_value: float = 0.0


class AnomalyDetector:
    """综合异常检测器：孤立森林 + LOF + Z-Score"""

    METHOD_IFOREST = "isolation_forest"
    METHOD_LOF = "local_outlier_factor"
    METHOD_ZSCORE = "z_score"
    METHOD_COMBINED = "combined"

    LEVEL_SEVERITY = {
        "DEBUG": 0.1,
        "INFO": 0.2,
        "WARNING": 0.5,
        "WARN": 0.5,
        "ERROR": 0.8,
        "CRITICAL": 1.0,
        "FATAL": 1.0,
        "TRACE": 0.05,
    }

    def __init__(
        self,
        contamination: float = 0.05,
        method: str = METHOD_COMBINED,
        iforest_estimators: int = 100,
        lof_neighbors: int = 20,
        zscore_threshold: float = 2.0,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.method = method
        self.iforest_estimators = iforest_estimators
        self.lof_neighbors = lof_neighbors
        self.zscore_threshold = zscore_threshold
        self.random_state = random_state

        self._iforest: Optional[IsolationForest] = None
        self._lof: Optional[LocalOutlierFactor] = None
        self._is_fitted = False

    def fit(self, X: np.ndarray, method: Optional[str] = None) -> "AnomalyDetector":
        method = method or self.method
        n_samples = X.shape[0]
        if n_samples < 2:
            raise ValueError("至少需要 2 个样本进行训练")

        contamination = min(self.contamination, 0.49)

        if method in (self.METHOD_IFOREST, self.METHOD_COMBINED):
            self._iforest = IsolationForest(
                n_estimators=self.iforest_estimators,
                contamination=contamination,
                random_state=self.random_state,
                n_jobs=-1,
            )
            self._iforest.fit(X)

        if method in (self.METHOD_LOF, self.METHOD_COMBINED):
            n_neighbors = min(self.lof_neighbors, n_samples - 1)
            self._lof = LocalOutlierFactor(
                n_neighbors=n_neighbors,
                contamination=contamination,
                novelty=True,
                n_jobs=-1,
            )
            self._lof.fit(X)

        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray, entries: Optional[List[LogEntry]] = None) -> List[AnomalyScore]:
        if not self._is_fitted:
            raise RuntimeError("检测器尚未训练")

        n_samples = X.shape[0]
        if n_samples == 0:
            return []

        scores_iforest = np.zeros(n_samples)
        scores_lof = np.zeros(n_samples)
        scores_zscore = np.zeros(n_samples)

        if self.method in (self.METHOD_IFOREST, self.METHOD_COMBINED) and self._iforest:
            raw_if = self._iforest.decision_function(X)
            scores_iforest = self._normalize(-raw_if)

        if self.method in (self.METHOD_LOF, self.METHOD_COMBINED) and self._lof:
            try:
                raw_lof = -self._lof.decision_function(X)
                scores_lof = self._normalize(raw_lof)
            except Exception:
                scores_lof = scores_iforest

        if self.method in (self.METHOD_ZSCORE, self.METHOD_COMBINED):
            scores_zscore = self._compute_zscore(X)

        if self.method == self.METHOD_IFOREST:
            combined = scores_iforest
        elif self.method == self.METHOD_LOF:
            combined = scores_lof
        elif self.method == self.METHOD_ZSCORE:
            combined = scores_zscore
        else:
            weights = np.array([0.35, 0.35, 0.30])
            combined = (
                weights[0] * scores_iforest +
                weights[1] * scores_lof +
                weights[2] * scores_zscore
            )

        results: List[AnomalyScore] = []
        threshold = self._compute_threshold(combined)

        for i in range(n_samples):
            entry = entries[i] if entries else None
            factors = self._extract_factors(
                i, X, scores_iforest, scores_lof, scores_zscore, combined, threshold, entry
            )
            severity = self._compute_severity(entry, combined[i])
            z_val = (combined[i] - combined.mean()) / (combined.std() + 1e-8)
            results.append(AnomalyScore(
                entry=entry,
                score=float(combined[i]),
                is_anomaly=combined[i] > threshold,
                method=self.method,
                contributing_factors=factors,
                severity=severity,
                z_value=float(z_val),
            ))
        return results

    def fit_predict(
        self,
        X: np.ndarray,
        entries: Optional[List[LogEntry]] = None,
    ) -> List[AnomalyScore]:
        self.fit(X)
        return self.predict(X, entries)

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        if len(scores) == 0:
            return scores
        min_val, max_val = scores.min(), scores.max()
        if max_val - min_val < 1e-8:
            return np.zeros_like(scores)
        return (scores - min_val) / (max_val - min_val)

    def _compute_zscore(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] < 2:
            return np.zeros(X.shape[0])
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-8
        z = np.abs((X - mean) / std)
        z_scores = np.mean(z, axis=1)
        return self._normalize(z_scores)

    def _compute_threshold(self, scores: np.ndarray) -> float:
        if len(scores) == 0:
            return 1.0
        percentile = 100 * (1 - self.contamination)
        return float(np.percentile(scores, percentile))

    def _extract_factors(
        self,
        idx: int,
        X: np.ndarray,
        scores_if: np.ndarray,
        scores_lof: np.ndarray,
        scores_z: np.ndarray,
        combined: np.ndarray,
        threshold: float,
        entry: Optional[LogEntry],
    ) -> List[str]:
        factors = []
        if self.method == self.METHOD_COMBINED:
            contribs = {
                "孤立森林": scores_if[idx],
                "局部离群因子": scores_lof[idx],
                "Z-Score": scores_z[idx],
            }
            sorted_methods = sorted(contribs.items(), key=lambda x: -x[1])
            for name, val in sorted_methods:
                if val > 0.5:
                    factors.append(f"{name}分数高({val:.2f})")
        if entry:
            level = entry.level.upper()
            if level in ("ERROR", "CRITICAL", "FATAL"):
                factors.append(f"日志级别:{level}")
        if combined[idx] > threshold * 1.3:
            factors.append("严重偏离正常模式")
        return factors

    def _compute_severity(self, entry: Optional[LogEntry], combined_score: float) -> float:
        level_sev = 0.2
        if entry:
            level_sev = self.LEVEL_SEVERITY.get(entry.level.upper(), 0.2)
        return min(1.0, 0.4 * combined_score + 0.6 * level_sev)


class WindowAnomalyDetector:
    """窗口级异常检测器，检测异常的日志序列"""

    def __init__(
        self,
        base_detector: AnomalyDetector,
        window_anomaly_threshold: float = 0.3,
    ):
        self.base_detector = base_detector
        self.window_anomaly_threshold = window_anomaly_threshold

    def evaluate_window(
        self,
        scores: List[AnomalyScore],
        window_id: int,
        start_line: int,
        end_line: int,
    ) -> Dict[str, Any]:
        n_total = len(scores)
        if n_total == 0:
            return {
                "window_id": window_id,
                "is_anomalous": False,
                "anomaly_ratio": 0.0,
                "avg_score": 0.0,
                "severity": 0.0,
                "start_line": start_line,
                "end_line": end_line,
                "anomalous_entries": [],
                "root_causes": [],
            }

        anomaly_scores = [s for s in scores if s.is_anomaly]
        n_anomaly = len(anomaly_scores)
        ratio = n_anomaly / n_total
        avg_score = float(np.mean([s.score for s in scores]))
        avg_severity = float(np.mean([s.severity for s in scores]))
        max_severity = float(np.max([s.severity for s in scores]))

        level_counts = Counter(s.entry.level.upper() for s in scores if s.entry)
        dominant_level = level_counts.most_common(1)[0][0] if level_counts else "INFO"

        root_causes = self._extract_root_causes(anomaly_scores, dominant_level)

        return {
            "window_id": window_id,
            "is_anomalous": ratio >= self.window_anomaly_threshold,
            "anomaly_ratio": ratio,
            "avg_score": avg_score,
            "severity": max(avg_severity, max_severity * 0.5),
            "start_line": start_line,
            "end_line": end_line,
            "n_total": n_total,
            "n_anomaly": n_anomaly,
            "dominant_level": dominant_level,
            "anomalous_entries": anomaly_scores,
            "root_causes": root_causes,
        }

    def _extract_root_causes(
        self,
        anomaly_scores: List[AnomalyScore],
        dominant_level: str,
    ) -> List[Dict[str, Any]]:
        causes = []
        if not anomaly_scores:
            return causes

        all_factors = Counter()
        level_counter = Counter()
        messages = []

        for s in anomaly_scores:
            for f in s.contributing_factors:
                all_factors[f] += 1
            if s.entry:
                level_counter[s.entry.level.upper()] += 1
                msg = s.entry.message[:100]
                if msg:
                    messages.append(msg)

        for level, count in level_counter.most_common(3):
            if level in ("ERROR", "CRITICAL", "FATAL", "WARNING"):
                causes.append({
                    "type": "level",
                    "level": level,
                    "description": f"检测到 {count} 条 {level} 级别日志",
                    "count": count,
                    "confidence": min(1.0, count / max(1, len(anomaly_scores)))
                })

        for factor, count in all_factors.most_common(3):
            causes.append({
                "type": "pattern",
                "pattern": factor,
                "description": f"模式异常: {factor}",
                "count": count,
                "confidence": count / max(1, len(anomaly_scores))
            })

        return causes

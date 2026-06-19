import sys
import numpy as np
from typing import List, Dict, Any, Optional, Iterator, Tuple
from dataclasses import dataclass, field
from collections import Counter

from ..preprocessing.parser import LogEntry
from ..preprocessing.stream_reader import StreamLogReader
from .sliding_window import SlidingWindow, Window
from .tfidf import LogTfidfVectorizer
from .anomaly_detector import AnomalyDetector, WindowAnomalyDetector, AnomalyScore
from .anomaly_clusterer import AnomalyClusterer, AnomalyGroup


@dataclass
class AnomalyResult:
    """最终异常检测结果"""
    entry: LogEntry
    score: float
    severity: float
    z_value: float
    is_anomaly: bool
    factors: List[str]
    window_id: int
    window_start_line: int
    window_end_line: int
    window_anomaly_ratio: float
    root_causes: List[Dict[str, Any]]
    rank: int = 0


@dataclass
class AnalysisSummary:
    """分析摘要统计"""
    total_lines: int = 0
    parsed_lines: int = 0
    unparsed_lines: int = 0
    decoding_error_lines: int = 0
    detected_encoding: str = ""
    total_windows: int = 0
    anomalous_windows: int = 0
    total_anomalies: int = 0
    anomaly_groups: int = 0
    by_level: Dict[str, int] = field(default_factory=dict)
    by_severity: Dict[str, int] = field(default_factory=dict)
    top_causes: List[Dict[str, Any]] = field(default_factory=list)
    processing_time: float = 0.0


class LogAnalyzer:
    """核心分析器：整合预处理、滑动窗口、TF-IDF、异常检测"""

    def __init__(
        self,
        log_type: str = "auto",
        window_size: int = 50,
        step_size: int = 25,
        contamination: float = 0.05,
        max_features: int = 5000,
        reduce_dim: bool = True,
        n_components: int = 80,
        detection_method: str = "combined",
        window_anomaly_threshold: float = 0.25,
        sample_size_for_training: int = 5000,
        encoding: str = "auto",
        cluster_similarity: float = 0.6,
        enable_clustering: bool = True,
    ):
        self.reader = StreamLogReader(
            log_type=log_type,
            encoding=encoding,
        )
        self.slider = SlidingWindow(
            window_size=window_size,
            step_size=step_size,
        )
        self.vectorizer = LogTfidfVectorizer(
            max_features=max_features,
            reduce_dim=reduce_dim,
            n_components=n_components,
        )
        self.detector = AnomalyDetector(
            contamination=contamination,
            method=detection_method,
        )
        self.window_detector = WindowAnomalyDetector(
            base_detector=self.detector,
            window_anomaly_threshold=window_anomaly_threshold,
        )
        self.enable_clustering = enable_clustering
        self.clusterer = AnomalyClusterer(
            similarity_threshold=cluster_similarity,
            use_tfidf=True,
        )
        self.sample_size = sample_size_for_training
        self._summary = AnalysisSummary()
        self._is_trained = False

    def analyze_file(
        self,
        file_path: str,
        progress_callback: Optional[Any] = None,
    ) -> Tuple[List[AnomalyResult], AnalysisSummary, List["AnomalyGroup"]]:
        """分析单个日志文件，返回 (异常列表, 摘要, 异常分组)"""
        import time
        start_time = time.time()

        if progress_callback:
            progress_callback("step", "检测文件编码并估算行数...")

        total_estimate = self.reader.estimate_total_lines(file_path)
        self._summary.total_lines = total_estimate
        self.reader._resolve_encoding(file_path)
        self._summary.detected_encoding = self.reader.resolved_encoding or ""

        if progress_callback:
            progress_callback(
                "step",
                f"检测到编码: {self._summary.detected_encoding}，采样 {min(self.sample_size, total_estimate)} 条训练模型...",
            )

        sample_entries = self.reader.sample_entries(
            file_path,
            sample_rate=min(1.0, self.sample_size / max(1, total_estimate)),
            max_samples=self.sample_size,
        )
        self._train_model(sample_entries)
        self._is_trained = True

        if progress_callback:
            progress_callback("step", "开始滑动窗口分析...")

        all_results: List[AnomalyResult] = []
        all_entries: List[LogEntry] = []
        window_results: List[Dict[str, Any]] = []

        last_progress = 0
        lines_seen = 0

        for chunk in self.reader.read_in_chunks(file_path):
            for entry in chunk:
                lines_seen += 1
                all_entries.append(entry)
                if entry.is_parsed:
                    self._summary.parsed_lines += 1
                else:
                    self._summary.unparsed_lines += 1
                level = entry.level.upper()
                self._summary.by_level[level] = self._summary.by_level.get(level, 0) + 1

                if len(all_entries) >= self.slider.window_size:
                    if progress_callback:
                        if lines_seen - last_progress >= max(1, total_estimate // 200):
                            last_progress = lines_seen
                            pct = (lines_seen / max(1, total_estimate)) * 100
                            progress_callback(
                                "progress",
                                lines_seen,
                                total_estimate,
                                min(100.0, pct),
                            )

                    window_result = self._process_window(all_entries, len(window_results) + 1)
                    window_results.append(window_result)
                    self._summary.total_windows += 1
                    if window_result["is_anomalous"]:
                        self._summary.anomalous_windows += 1

                    anomaly_entries = self._collect_window_anomalies(all_entries, window_result)
                    all_results.extend(anomaly_entries)

                    step = self.slider.step_size
                    all_entries = all_entries[step:]

        if all_entries:
            window_result = self._process_window(all_entries, len(window_results) + 1)
            window_results.append(window_result)
            self._summary.total_windows += 1
            if window_result["is_anomalous"]:
                self._summary.anomalous_windows += 1
            anomaly_entries = self._collect_window_anomalies(all_entries, window_result)
            all_results.extend(anomaly_entries)

        self._summary.decoding_error_lines = getattr(self.reader, "decoding_error_count", 0)

        all_results = self._deduplicate_and_rank(all_results)
        self._summary.total_anomalies = len(all_results)
        self._summarize_causes(all_results)
        self._summarize_severity(all_results)

        groups: List[AnomalyGroup] = []
        if self.enable_clustering and all_results:
            if progress_callback:
                progress_callback("step", f"将 {len(all_results)} 条异常聚类分组...")
            groups = self.clusterer.cluster(all_results, self.vectorizer)
            self._summary.anomaly_groups = len(groups)

        self._summary.processing_time = time.time() - start_time

        if progress_callback:
            progress_callback("progress", total_estimate, total_estimate, 100.0)

        return all_results, self._summary, groups

    def _train_model(self, sample_entries: List[LogEntry]):
        if len(sample_entries) < 10:
            raise ValueError(f"可用样本太少 ({len(sample_entries)})，无法训练模型")
        self.vectorizer.fit(sample_entries)
        X = self.vectorizer.transform(sample_entries)
        self.detector.fit(X)

    def _process_window(self, entries: List[LogEntry], window_id: int) -> Dict[str, Any]:
        X = self.vectorizer.transform(entries)
        scores = self.detector.predict(X, entries)
        start_line = entries[0].line_number if entries else 0
        end_line = entries[-1].line_number if entries else 0
        return self.window_detector.evaluate_window(scores, window_id, start_line, end_line)

    def _collect_window_anomalies(
        self,
        entries: List[LogEntry],
        window_result: Dict[str, Any],
    ) -> List[AnomalyResult]:
        results = []
        X = self.vectorizer.transform(entries)
        scores = self.detector.predict(X, entries)

        for i, s in enumerate(scores):
            if s.is_anomaly or window_result["is_anomalous"]:
                results.append(AnomalyResult(
                    entry=s.entry,
                    score=s.score,
                    severity=s.severity,
                    z_value=s.z_value,
                    is_anomaly=s.is_anomaly,
                    factors=s.contributing_factors,
                    window_id=window_result["window_id"],
                    window_start_line=window_result["start_line"],
                    window_end_line=window_result["end_line"],
                    window_anomaly_ratio=window_result["anomaly_ratio"],
                    root_causes=window_result["root_causes"],
                ))
        return results

    def _deduplicate_and_rank(self, results: List[AnomalyResult]) -> List[AnomalyResult]:
        seen = {}
        for r in results:
            key = r.entry.line_number
            if key not in seen or r.severity > seen[key].severity:
                seen[key] = r

        unique = list(seen.values())
        unique.sort(key=lambda x: (-x.severity, -x.score))

        for i, r in enumerate(unique):
            r.rank = i + 1

        return unique

    def _summarize_causes(self, results: List[AnomalyResult]):
        cause_counter = Counter()
        for r in results:
            for cause in r.root_causes:
                desc = cause.get("description", str(cause))
                cause_counter[desc] += 1
        self._summary.top_causes = [
            {"description": desc, "count": count}
            for desc, count in cause_counter.most_common(10)
        ]

    def _summarize_severity(self, results: List[AnomalyResult]):
        buckets = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for r in results:
            if r.severity >= 0.8:
                buckets["critical"] += 1
            elif r.severity >= 0.6:
                buckets["high"] += 1
            elif r.severity >= 0.3:
                buckets["medium"] += 1
            else:
                buckets["low"] += 1
        self._summary.by_severity = buckets

    def get_top_anomalies(
        self,
        results: List[AnomalyResult],
        top_n: int = 20,
        min_severity: float = 0.0,
    ) -> List[AnomalyResult]:
        return [r for r in results if r.severity >= min_severity][:top_n]

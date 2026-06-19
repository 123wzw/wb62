import re
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
from collections import Counter

from .tfidf import LogTfidfVectorizer

if TYPE_CHECKING:
    from .analyzer import AnomalyResult

AnomalyResultT = Any


@dataclass
class AnomalyGroup:
    """一组相似的异常"""
    group_id: int
    representative: AnomalyResultT
    members: List[AnomalyResultT] = field(default_factory=list)
    avg_severity: float = 0.0
    max_severity: float = 0.0
    avg_score: float = 0.0
    pattern: str = ""
    common_factors: List[str] = field(default_factory=list)
    line_range: Tuple[int, int] = (0, 0)

    @property
    def size(self) -> int:
        return len(self.members)


class AnomalyClusterer:
    """异常聚类器：将相似异常聚合为组，减少重复输出"""

    NUMBER_PATTERN = re.compile(r'\b\d+\b')
    IP_PATTERN = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')
    PATH_PATTERN = re.compile(r'/[^\s]+')
    UUID_PATTERN = re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
    HEX_PATTERN = re.compile(r'\b0x[0-9a-fA-F]+\b')

    def __init__(
        self,
        similarity_threshold: float = 0.6,
        use_tfidf: bool = True,
        max_groups: int = 100,
        min_group_size: int = 1,
    ):
        self.similarity_threshold = similarity_threshold
        self.use_tfidf = use_tfidf
        self.max_groups = max_groups
        self.min_group_size = min_group_size
        self._vectorizer: Optional[LogTfidfVectorizer] = None

    def _normalize_pattern(self, text: str) -> str:
        """将日志文本中的变量替换为占位符，提取模式"""
        t = text
        t = self.UUID_PATTERN.sub('<UUID>', t)
        t = self.IP_PATTERN.sub('<IP>', t)
        t = self.HEX_PATTERN.sub('<HEX>', t)
        t = self.NUMBER_PATTERN.sub('<N>', t)
        t = self.PATH_PATTERN.sub('<PATH>', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    def _simple_similarity(self, a: str, b: str) -> float:
        """简单相似度：基于归一化模式和 token 重叠"""
        pat_a = self._normalize_pattern(a)
        pat_b = self._normalize_pattern(b)

        if pat_a == pat_b:
            return 1.0

        tokens_a = set(pat_a.split())
        tokens_b = set(pat_b.split())
        if not tokens_a or not tokens_b:
            return 0.0

        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        jaccard = len(intersection) / len(union)

        if pat_a in pat_b or pat_b in pat_a:
            jaccard = max(jaccard, 0.7)

        return jaccard

    def cluster(
        self,
        anomalies: List[AnomalyResultT],
        vectorizer: Optional[LogTfidfVectorizer] = None,
    ) -> List[AnomalyGroup]:
        """对异常列表进行聚类分组"""
        if not anomalies:
            return []

        sorted_anomalies = sorted(anomalies, key=lambda x: -x.severity)
        groups: List[AnomalyGroup] = []

        if self.use_tfidf and vectorizer is not None and len(anomalies) >= 2:
            try:
                return self._cluster_with_tfidf(sorted_anomalies, vectorizer)
            except Exception:
                pass

        return self._cluster_simple(sorted_anomalies)

    def _cluster_simple(
        self,
        sorted_anomalies: List[AnomalyResultT],
    ) -> List[AnomalyGroup]:
        """基于简单文本相似度的贪心聚类"""
        groups: List[AnomalyGroup] = []

        for anomaly in sorted_anomalies:
            best_group = None
            best_sim = -1.0

            for group in groups:
                rep_text = group.representative.entry.message
                cur_text = anomaly.entry.message
                sim = self._simple_similarity(rep_text, cur_text)
                if sim > best_sim:
                    best_sim = sim
                    best_group = group

            if best_group and best_sim >= self.similarity_threshold:
                best_group.members.append(anomaly)
                self._update_group_stats(best_group)
            else:
                if len(groups) >= self.max_groups:
                    smallest = min(groups, key=lambda g: g.size)
                    smallest.members.append(anomaly)
                    self._update_group_stats(smallest)
                else:
                    new_group = AnomalyGroup(
                        group_id=len(groups) + 1,
                        representative=anomaly,
                        members=[anomaly],
                        pattern=self._normalize_pattern(anomaly.entry.message),
                    )
                    self._update_group_stats(new_group)
                    groups.append(new_group)

        groups.sort(key=lambda g: (-g.max_severity, -g.size))
        return groups

    def _cluster_with_tfidf(
        self,
        sorted_anomalies: List[AnomalyResultT],
        vectorizer: LogTfidfVectorizer,
    ) -> List[AnomalyGroup]:
        """基于 TF-IDF 余弦相似度的聚类"""
        groups: List[AnomalyGroup] = []
        group_vectors: List[np.ndarray] = []

        entries = [a.entry for a in sorted_anomalies]
        vectors = vectorizer.transform(entries)

        for i, anomaly in enumerate(sorted_anomalies):
            vec = vectors[i]
            best_group_idx = -1
            best_sim = -1.0

            for j, gvec in enumerate(group_vectors):
                sim = float(np.dot(vec, gvec) / (np.linalg.norm(vec) * np.linalg.norm(gvec) + 1e-8))
                if sim > best_sim:
                    best_sim = sim
                    best_group_idx = j

            if best_group_idx >= 0 and best_sim >= self.similarity_threshold:
                group = groups[best_group_idx]
                group.members.append(anomaly)
                self._update_group_stats(group)
                n = group.size
                group_vectors[best_group_idx] = ((n - 1) / n) * group_vectors[best_group_idx] + (1 / n) * vec
            else:
                if len(groups) >= self.max_groups:
                    min_idx = min(range(len(groups)), key=lambda j: groups[j].size)
                    group = groups[min_idx]
                    group.members.append(anomaly)
                    self._update_group_stats(group)
                    n = group.size
                    group_vectors[min_idx] = ((n - 1) / n) * group_vectors[min_idx] + (1 / n) * vec
                else:
                    new_group = AnomalyGroup(
                        group_id=len(groups) + 1,
                        representative=anomaly,
                        members=[anomaly],
                        pattern=self._normalize_pattern(anomaly.entry.message),
                    )
                    self._update_group_stats(new_group)
                    groups.append(new_group)
                    group_vectors.append(vec.copy())

        groups.sort(key=lambda g: (-g.max_severity, -g.size))
        for i, g in enumerate(groups):
            g.group_id = i + 1

        return groups

    def _update_group_stats(self, group: AnomalyGroup):
        """更新组的统计信息"""
        if not group.members:
            return

        severities = [m.severity for m in group.members]
        scores = [m.score for m in group.members]
        lines = [m.entry.line_number for m in group.members]

        group.avg_severity = float(np.mean(severities))
        group.max_severity = float(np.max(severities))
        group.avg_score = float(np.mean(scores))
        group.line_range = (min(lines), max(lines))

        most_severe = max(group.members, key=lambda m: m.severity)
        group.representative = most_severe

        all_factors = Counter()
        for m in group.members:
            for f in m.factors:
                all_factors[f] += 1
        group.common_factors = [f for f, _ in all_factors.most_common(5)]

        if group.size >= 3:
            all_patterns = Counter()
            for m in group.members:
                pat = self._normalize_pattern(m.entry.message)
                all_patterns[pat] += 1
            group.pattern = all_patterns.most_common(1)[0][0]
        else:
            group.pattern = self._normalize_pattern(most_severe.entry.message)

    def summarize_groups(self, groups: List[AnomalyGroup]) -> List[Dict[str, Any]]:
        """生成组的摘要信息"""
        summary = []
        for g in groups:
            summary.append({
                "group_id": g.group_id,
                "size": g.size,
                "avg_severity": g.avg_severity,
                "max_severity": g.max_severity,
                "representative_message": g.representative.entry.message,
                "pattern": g.pattern,
                "common_factors": g.common_factors,
                "line_range": g.line_range,
                "level": g.representative.entry.level,
            })
        return summary

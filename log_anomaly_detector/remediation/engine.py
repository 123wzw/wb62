import json
import os
import re
from typing import List, Dict, Any, Optional, Tuple

from ..analysis.anomaly_clusterer import AnomalyGroup


class RemediationEngine:
    """基于本地知识库的修复建议匹配引擎"""

    DEFAULT_KB_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json"
    )

    def __init__(
        self,
        knowledge_base_path: Optional[str] = None,
        min_confidence: float = 0.2,
        max_suggestions: int = 8,
    ):
        self.kb_path = knowledge_base_path or self.DEFAULT_KB_PATH
        self.min_confidence = min_confidence
        self.max_suggestions = max_suggestions
        self.rules: List[Dict[str, Any]] = []
        self._load_knowledge_base()

    def _load_knowledge_base(self):
        if not os.path.isfile(self.kb_path):
            self.rules = []
            return
        try:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.rules = data.get("rules", []) if isinstance(data, dict) else list(data)
        except Exception:
            self.rules = []

    def reload(self):
        self._load_knowledge_base()

    def _score_rule(
        self, rule: Dict[str, Any], group: AnomalyGroup
    ) -> Tuple[float, List[str]]:
        keywords = [str(k).lower() for k in rule.get("keywords", [])]
        target_levels = [str(l).upper() for l in rule.get("levels", [])]

        text_bundle_parts = [
            group.pattern or "",
            group.representative.entry.message,
            group.representative.entry.raw_line,
            " ".join(group.common_factors),
        ]
        root_causes = getattr(group.representative, "root_causes", []) or []
        for rc in root_causes:
            if isinstance(rc, dict):
                text_bundle_parts.append(str(rc.get("description", "")))
        haystack = " \n ".join(str(p) for p in text_bundle_parts).lower()

        matched_keywords: List[str] = []
        for kw in keywords:
            if not kw:
                continue
            if re.search(r'\b' + re.escape(kw) + r'\b', haystack) or kw in haystack:
                matched_keywords.append(kw)

        keyword_score = 0.0
        if keywords:
            keyword_score = len(matched_keywords) / max(1, len(keywords))

        level_score = 0.0
        group_level = group.representative.entry.level.upper()
        if target_levels:
            if group_level in target_levels:
                level_score = 0.4
            elif group_level == "CRITICAL":
                level_score = 0.2
            elif group_level == "ERROR":
                level_score = 0.15

        severity_boost = min(0.2, group.max_severity * 0.2)
        size_boost = min(0.2, group.size / 50.0)

        total_score = 0.55 * keyword_score + level_score + severity_boost + size_boost
        return min(1.0, total_score), matched_keywords

    def suggest_for_group(
        self, group: AnomalyGroup
    ) -> List[Dict[str, Any]]:
        scored: List[Tuple[float, List[str], Dict[str, Any]]] = []
        for rule in self.rules:
            score, matched = self._score_rule(rule, group)
            if score >= self.min_confidence:
                scored.append((score, matched, rule))

        scored.sort(key=lambda x: -x[0])
        results = []
        for score, matched, rule in scored[: self.max_suggestions]:
            results.append({
                "rule_id": rule.get("id"),
                "title": rule.get("title", "未命名建议"),
                "description": rule.get("description", ""),
                "confidence": round(float(score), 3),
                "matched_keywords": matched,
                "steps": rule.get("steps", []),
                "references": rule.get("references", []),
                "group_id": group.group_id,
            })
        return results

    def suggest(
        self, groups: List[AnomalyGroup], top_per_group: int = 2
    ) -> List[Dict[str, Any]]:
        all_suggestions: List[Dict[str, Any]] = []
        seen_titles = set()
        for group in sorted(groups, key=lambda g: (-g.max_severity, -g.size)):
            suggestions = self.suggest_for_group(group)[:top_per_group]
            for s in suggestions:
                key = (s.get("rule_id"), s.get("title"))
                if key in seen_titles:
                    continue
                seen_titles.add(key)
                all_suggestions.append(s)
        all_suggestions.sort(key=lambda s: -s.get("confidence", 0))
        return all_suggestions[: self.max_suggestions]

import re
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from ..preprocessing.parser import LogEntry


class LogTfidfVectorizer:
    """日志专用的TF-IDF特征提取器，支持流式特征积累"""

    SPECIAL_TOKENS = {
        r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}': 'TIMESTAMP',
        r'\d{2}:\d{2}:\d{2}': 'TIME',
        r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b': 'IP_ADDR',
        r'\b\d+\.\d+\.\d+\.\d+(:\d+)?\b': 'IP_WITH_PORT',
        r'\b(?:[0-9a-fA-F]{2,}:){2,7}[0-9a-fA-F]{0,4}\b': 'MAC_ADDR',
        r'\b[0-9a-fA-F-]{8,}\b': 'HEX_STR',
        r'\b\d+\b': 'NUMBER',
        r'/[^\s]+': 'FILE_PATH',
        r'0x[0-9a-fA-F]+': 'HEX_ADDR',
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b': 'EMAIL',
        r'https?://[^\s]+': 'URL',
        r'u?[\u4e00-\u9fff]+': 'CJK_TEXT',
        r'\[[^\]]*\]': 'BRACKET_CONTENT',
    }

    LEVEL_WEIGHTS = {
        "DEBUG": 0.5,
        "INFO": 1.0,
        "WARNING": 1.5,
        "WARN": 1.5,
        "ERROR": 3.0,
        "CRITICAL": 4.0,
        "FATAL": 5.0,
        "TRACE": 0.3,
    }

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        use_preprocess: bool = True,
        reduce_dim: bool = True,
        n_components: int = 100,
        min_df: int = 2,
        max_df: float = 0.95,
    ):
        self.use_preprocess = use_preprocess
        self.reduce_dim = reduce_dim
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            token_pattern=r'(?u)\b\w+\b',
        )

        self.svd: Optional[TruncatedSVD] = None
        if reduce_dim:
            self.svd = TruncatedSVD(n_components=n_components, random_state=42)

        self._is_fitted = False
        self._compiled_patterns = [
            (re.compile(p), repl) for p, repl in self.SPECIAL_TOKENS.items()
        ]

    def _preprocess_text(self, text: str) -> str:
        """预处理日志文本"""
        if not self.use_preprocess:
            return text
        for pattern, replacement in self._compiled_patterns:
            text = pattern.sub(f' {replacement} ', text)
        return text

    def entry_to_text(self, entry: LogEntry) -> str:
        """将日志条目转换为文本特征文本"""
        parts = []
        parts.append(f"[{entry.level}]")
        if entry.source:
            parts.append(f"<{entry.source}>")
        parts.append(entry.message)
        for key, value in entry.fields.items():
            parts.append(f"{key}={value}")
        return self._preprocess_text(" ".join(parts))

    def _get_level_weight(self, level: str) -> float:
        return self.LEVEL_WEIGHTS.get(level.upper(), 1.0)

    def fit(self, entries: List[LogEntry]) -> "LogTfidfVectorizer":
        """训练 TF-IDF 模型"""
        texts = [self.entry_to_text(e) for e in entries]
        if len(texts) < 2:
            raise ValueError("训练数据至少需要 2 条日志")
        self.vectorizer.fit(texts)
        if self.reduce_dim:
            X = self.vectorizer.transform(texts)
            n_components = min(self.svd.n_components, X.shape[1] - 1)
            if n_components > 0:
                self.svd = TruncatedSVD(n_components=n_components, random_state=42)
                self.svd.fit(X)
        self._is_fitted = True
        return self

    def fit_texts(self, texts: List[str]) -> "LogTfidfVectorizer":
        processed = [self._preprocess_text(t) for t in texts]
        if len(processed) < 2:
            raise ValueError("训练数据至少需要 2 条文本")
        self.vectorizer.fit(processed)
        if self.reduce_dim:
            X = self.vectorizer.transform(processed)
            n_components = min(self.svd.n_components, X.shape[1] - 1)
            if n_components > 0:
                self.svd = TruncatedSVD(n_components=n_components, random_state=42)
                self.svd.fit(X)
        self._is_fitted = True
        return self

    def transform(self, entries: List[LogEntry]) -> np.ndarray:
        """将日志转换为特征向量"""
        if not self._is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit()")
        texts = [self.entry_to_text(e) for e in entries]
        X = self.vectorizer.transform(texts)
        weights = np.array([self._get_level_weight(e.level) for e in entries]).reshape(-1, 1)
        if self.reduce_dim and self.svd:
            X = self.svd.transform(X)
        else:
            X = X.toarray() if hasattr(X, 'toarray') else X
        X = X * weights
        return normalize(X, norm='l2', axis=1)

    def transform_texts(self, texts: List[str]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("模型尚未训练")
        processed = [self._preprocess_text(t) for t in texts]
        X = self.vectorizer.transform(processed)
        if self.reduce_dim and self.svd:
            X = self.svd.transform(X)
        else:
            X = X.toarray() if hasattr(X, 'toarray') else X
        return normalize(X, norm='l2', axis=1)

    def fit_transform(self, entries: List[LogEntry]) -> np.ndarray:
        self.fit(entries)
        return self.transform(entries)

    def get_feature_names(self) -> List[str]:
        return self.vectorizer.get_feature_names_out().tolist()

    def extract_top_terms(self, entry: LogEntry, top_k: int = 5) -> List[Tuple[str, float]]:
        """提取单条日志的关键特征词"""
        if not self._is_fitted:
            raise RuntimeError("模型尚未训练")
        text = self.entry_to_text(entry)
        vec = self.vectorizer.transform([text]).toarray()[0]
        feature_names = self.get_feature_names()
        indices = vec.argsort()[-top_k:][::-1]
        return [(feature_names[i], vec[i]) for i in indices if vec[i] > 0]

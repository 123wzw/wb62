import os
from typing import Iterator, List, Callable, Optional, Generator, Tuple
from .parser import LogParser, LogEntry


COMMON_ENCODINGS = [
    "utf-8",
    "utf-8-sig",
    "gbk",
    "gb2312",
    "gb18030",
    "big5",
    "shift_jis",
    "euc-jp",
    "latin-1",
]


class StreamLogReader:
    """流式日志读取器，支持按行读取大文件，支持多编码容错"""

    def __init__(
        self,
        log_type: str = "auto",
        encoding: str = "auto",
        errors: str = "replace",
        chunk_size: int = 1000,
        encoding_candidates: Optional[List[str]] = None,
    ):
        self.parser = LogParser(log_type=log_type)
        self.encoding = encoding
        self.errors = errors
        self.chunk_size = chunk_size
        self.encoding_candidates = encoding_candidates or COMMON_ENCODINGS
        self._resolved_encoding: Optional[str] = None
        self._decoding_error_count = 0

    def _detect_encoding(self, file_path: str, sample_size: int = 200 * 1024) -> str:
        """通过采样尝试解码来自动检测文件编码"""
        if self.encoding and self.encoding.lower() != "auto":
            return self.encoding

        try:
            import chardet
            with open(file_path, "rb") as f:
                raw = f.read(sample_size)
            result = chardet.detect(raw)
            if result and result.get("encoding") and result.get("confidence", 0) > 0.6:
                return result["encoding"]
        except ImportError:
            pass
        except Exception:
            pass

        with open(file_path, "rb") as f:
            raw = f.read(sample_size)

        best_encoding = "latin-1"
        best_score = -1
        for enc in self.encoding_candidates:
            try:
                decoded = raw.decode(enc, errors="strict")
                printable_ratio = sum(1 for c in decoded if c.isprintable() or c in "\r\n\t") / max(1, len(decoded))
                if printable_ratio > best_score:
                    best_score = printable_ratio
                    best_encoding = enc
                    if printable_ratio > 0.98:
                        break
            except (UnicodeDecodeError, LookupError):
                continue

        return best_encoding

    def _resolve_encoding(self, file_path: str) -> str:
        if self._resolved_encoding:
            return self._resolved_encoding
        if self.encoding and self.encoding.lower() != "auto":
            self._resolved_encoding = self.encoding
        else:
            self._resolved_encoding = self._detect_encoding(file_path)
        return self._resolved_encoding

    def _safe_decode_line(self, line_bytes: bytes, encoding: str) -> Tuple[str, bool]:
        """安全解码一行，返回 (文本, 是否有解码错误)"""
        try:
            return line_bytes.decode(encoding, errors="strict"), False
        except UnicodeDecodeError:
            try:
                return line_bytes.decode(encoding, errors=self.errors), True
            except Exception:
                try:
                    return line_bytes.decode("latin-1", errors="replace"), True
                except Exception as e:
                    return f"[DECODE_ERROR] {repr(e)}", True

    def read_file(self, file_path: str) -> Iterator[LogEntry]:
        """逐行读取并解析日志文件，支持编码容错，单条乱码不崩溃"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"日志文件不存在: {file_path}")

        encoding = self._resolve_encoding(file_path)
        self._decoding_error_count = 0

        line_number = 0
        try:
            with open(file_path, "r", encoding=encoding, errors=self.errors) as f:
                for line in f:
                    line_number += 1
                    if "\ufffd" in line:
                        self._decoding_error_count += 1
                    entry = self.parser.parse(line, line_number)
                    if not entry.is_parsed and "\ufffd" in line:
                        entry.fields["decode_error"] = True
                    yield entry
            return
        except UnicodeDecodeError:
            pass
        except Exception:
            pass

        line_number = 0
        with open(file_path, "rb") as f:
            for line_bytes in f:
                line_number += 1
                line, has_error = self._safe_decode_line(line_bytes, encoding)
                if has_error:
                    self._decoding_error_count += 1
                if line.endswith("\n"):
                    line = line[:-1]
                if line.endswith("\r"):
                    line = line[:-1]
                entry = self.parser.parse(line, line_number)
                if has_error:
                    entry.fields["decode_error"] = True
                    entry.fields["raw_bytes_len"] = len(line_bytes)
                yield entry

    def read_files(self, file_paths: List[str]) -> Iterator[LogEntry]:
        """读取多个日志文件"""
        for path in file_paths:
            for entry in self.read_file(path):
                yield entry

    def read_in_chunks(self, file_path: str) -> Iterator[List[LogEntry]]:
        """分块读取日志文件，每块返回 chunk_size 条日志"""
        chunk: List[LogEntry] = []
        for entry in self.read_file(file_path):
            chunk.append(entry)
            if len(chunk) >= self.chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    def filter_entries(
        self,
        entries: Iterator[LogEntry],
        predicate: Callable[[LogEntry], bool],
    ) -> Iterator[LogEntry]:
        """按条件过滤日志条目"""
        for entry in entries:
            if predicate(entry):
                yield entry

    def sample_entries(
        self,
        file_path: str,
        sample_rate: float = 0.1,
        max_samples: Optional[int] = None,
    ) -> List[LogEntry]:
        """采样读取日志（用于快速预览或模型训练）"""
        import random
        samples: List[LogEntry] = []
        count = 0
        for entry in self.read_file(file_path):
            count += 1
            if random.random() < sample_rate:
                samples.append(entry)
                if max_samples and len(samples) >= max_samples:
                    break
        return samples

    def estimate_total_lines(self, file_path: str) -> int:
        """估算文件总行数（快速，不实际读取所有内容）"""
        total = 0
        with open(file_path, "rb") as f:
            while True:
                buffer = f.read(1024 * 1024)
                if not buffer:
                    break
                total += buffer.count(b"\n")
        return total

    def tail(
        self,
        file_path: str,
        n: int = 100,
    ) -> List[LogEntry]:
        """读取文件最后 N 行（类似 tail 命令）"""
        encoding = self._resolve_encoding(file_path)
        BUFSIZ = 1024 * 1024
        with open(file_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            block = -1
            data = b""
            lines_found = 0

            while file_size > 0 and lines_found < n:
                if file_size - BUFSIZ > 0:
                    f.seek(block * BUFSIZ, os.SEEK_END)
                    new_data = f.read(BUFSIZ)
                    data = new_data + data
                    lines_found = data.count(b"\n")
                else:
                    f.seek(0, 0)
                    data = f.read(file_size) + data
                    lines_found = data.count(b"\n")
                    break
                block -= 1
                file_size -= BUFSIZ

            byte_lines = data.splitlines()[-n:]
            decoded_lines = []
            for bline in byte_lines:
                text, _ = self._safe_decode_line(bline, encoding)
                decoded_lines.append(text)

            total_estimate = self.estimate_total_lines(file_path)
            start_line = max(0, total_estimate - len(decoded_lines))

            result = []
            for i, line in enumerate(decoded_lines):
                entry = self.parser.parse(line, start_line + i + 1)
                result.append(entry)
            return result

    @property
    def decoding_error_count(self) -> int:
        """返回当前文件已发生的解码错误次数"""
        return self._decoding_error_count

    @property
    def resolved_encoding(self) -> Optional[str]:
        """返回实际检测到/使用的编码"""
        return self._resolved_encoding

import re
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any


@dataclass
class LogEntry:
    """单条日志条目数据结构"""
    raw_line: str
    timestamp: Optional[datetime] = None
    level: str = "INFO"
    source: str = "unknown"
    message: str = ""
    fields: Dict[str, Any] = field(default_factory=dict)
    line_number: int = 0
    is_parsed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "level": self.level,
            "source": self.source,
            "message": self.message,
            "fields": self.fields,
            "line_number": self.line_number,
        }


class LogParser:
    """多格式日志解析器，支持系统日志、Nginx访问日志、自定义App日志"""

    NGINX_PATTERN = re.compile(
        r'^(?P<ip>\S+)\s+(?P<host>\S+)\s+(?P<user>\S+)\s+'
        r'\[(?P<time>[^\]]+)\]\s+"(?P<method>\S+)\s+(?P<path>\S+)\s+(?P<proto>[^"]+)"\s+'
        r'(?P<status>\d{3})\s+(?P<size>\d+)\s+"(?P<referer>[^"]*)"\s+"(?P<agent>[^"]*)"'
    )

    NGINX_TIME_FORMATS = [
        "%d/%b/%Y:%H:%M:%S %z",
        "%d/%b/%Y:%H:%M:%S",
    ]

    SYSLOG_PATTERNS = [
        re.compile(
            r'^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+'
            r'(?P<host>\S+)\s+(?P<process>[^\[:]+)(?:\[(?P<pid>\d+)\])?:\s+(?P<message>.*)$'
        ),
        re.compile(
            r'^(?P<time>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+'
            r'(?P<host>\S+)\s+(?P<process>[^\[:]+)(?:\[(?P<pid>\d+)\])?:\s+(?P<message>.*)$'
        ),
    ]

    SYSLOG_MONTHS = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
    }

    APP_LOG_PATTERNS = [
        re.compile(
            r'^(?P<time>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+'
            r'\[(?P<level>[A-Z]+)\]\s+(?P<message>.*)$'
        ),
        re.compile(
            r'^(?P<time>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\s+'
            r'(?P<level>[A-Z]+)\s+(?P<logger>[^\s:]+):\s+(?P<message>.*)$'
        ),
        re.compile(
            r'^\[(?P<time>[^\]]+)\]\s+(?P<level>[A-Z]+)\s+(?P<message>.*)$'
        ),
    ]

    LEVEL_PATTERN = re.compile(r'\b(DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL|TRACE)\b', re.IGNORECASE)

    def __init__(self, log_type: str = "auto"):
        self.log_type = log_type.lower()
        self._current_year = datetime.now().year

    def parse(self, line: str, line_number: int = 0) -> LogEntry:
        """解析单行日志"""
        line = line.rstrip("\n\r")
        if not line.strip():
            return LogEntry(raw_line=line, line_number=line_number)

        entry = LogEntry(raw_line=line, line_number=line_number)

        if self.log_type == "nginx":
            parsed = self._parse_nginx(line)
        elif self.log_type == "syslog" or self.log_type == "system":
            parsed = self._parse_syslog(line)
        elif self.log_type == "app":
            parsed = self._parse_app_log(line)
        else:
            parsed = self._parse_auto(line)

        if parsed:
            for key, value in parsed.items():
                if hasattr(entry, key) and value is not None:
                    setattr(entry, key, value)
            entry.is_parsed = True
        else:
            entry.message = line
            entry.level = self._extract_level(line) or "INFO"
            entry.is_parsed = False

        if not entry.source:
            entry.source = self.log_type if self.log_type != "auto" else "unknown"

        return entry

    def _parse_auto(self, line: str) -> Optional[Dict[str, Any]]:
        """自动识别日志格式并解析"""
        result = self._parse_nginx(line)
        if result:
            return result
        result = self._parse_syslog(line)
        if result:
            return result
        return self._parse_app_log(line)

    def _parse_nginx(self, line: str) -> Optional[Dict[str, Any]]:
        """解析Nginx访问日志"""
        match = self.NGINX_PATTERN.match(line)
        if not match:
            return None

        data = match.groupdict()
        timestamp = self._parse_nginx_time(data.get("time", ""))
        level = self._status_to_level(int(data.get("status", 200)))

        return {
            "timestamp": timestamp,
            "level": level,
            "source": "nginx",
            "message": f"{data['method']} {data['path']} {data['status']}",
            "fields": {
                "ip": data["ip"],
                "method": data["method"],
                "path": data["path"],
                "status": int(data["status"]),
                "size": int(data["size"]),
                "referer": data["referer"],
                "user_agent": data["agent"],
            }
        }

    def _parse_nginx_time(self, time_str: str) -> Optional[datetime]:
        for fmt in self.NGINX_TIME_FORMATS:
            try:
                return datetime.strptime(time_str, fmt)
            except ValueError:
                continue
        return None

    def _status_to_level(self, status: int) -> str:
        if status >= 500:
            return "ERROR"
        elif status >= 400:
            return "WARNING"
        elif status >= 300:
            return "INFO"
        else:
            return "DEBUG"

    def _parse_syslog(self, line: str) -> Optional[Dict[str, Any]]:
        """解析系统日志（syslog格式）"""
        for pattern in self.SYSLOG_PATTERNS:
            match = pattern.match(line)
            if match:
                data = match.groupdict()
                timestamp = self._parse_syslog_timestamp(data)
                level = self._extract_level(data.get("message", "")) or "INFO"
                fields = {}
                if data.get("host"):
                    fields["host"] = data["host"]
                if data.get("process"):
                    fields["process"] = data["process"]
                if data.get("pid"):
                    fields["pid"] = data["pid"]
                return {
                    "timestamp": timestamp,
                    "level": level,
                    "source": "syslog",
                    "message": data.get("message", line),
                    "fields": fields,
                }
        return None

    def _parse_syslog_timestamp(self, data: Dict[str, str]) -> Optional[datetime]:
        if "time" in data and "month" not in data:
            return self._parse_timestamp(data["time"])
        if "month" in data and "day" in data and "time" in data:
            try:
                month = self.SYSLOG_MONTHS.get(data["month"], 1)
                day = int(data["day"])
                h, m, s = map(int, data["time"].split(":"))
                return datetime(self._current_year, month, day, h, m, s)
            except (ValueError, KeyError):
                return None
        return None

    def _parse_app_log(self, line: str) -> Optional[Dict[str, Any]]:
        """解析应用程序日志"""
        for pattern in self.APP_LOG_PATTERNS:
            match = pattern.match(line)
            if match:
                data = match.groupdict()
                timestamp = self._parse_timestamp(data.get("time", ""))
                level = data.get("level") or self._extract_level(line) or "INFO"
                fields = {}
                if data.get("logger"):
                    fields["logger"] = data["logger"]
                return {
                    "timestamp": timestamp,
                    "level": level.upper(),
                    "source": "app",
                    "message": data.get("message", line),
                    "fields": fields,
                }
        return None

    def _parse_timestamp(self, time_str: str) -> Optional[datetime]:
        if not time_str:
            return None
        formats = [
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S,%f",
            "%Y-%m-%d %H:%M:%S%z",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
        ]
        time_str = time_str.strip()
        for fmt in formats:
            try:
                return datetime.strptime(time_str, fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(time_str.replace("Z", "+00:00"))
        except ValueError:
            return None

    def _extract_level(self, text: str) -> Optional[str]:
        match = self.LEVEL_PATTERN.search(text)
        if match:
            level = match.group(1).upper()
            if level == "WARN":
                return "WARNING"
            if level == "FATAL":
                return "CRITICAL"
            return level
        return None

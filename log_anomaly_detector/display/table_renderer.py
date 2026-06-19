from typing import List, Dict, Any, Optional
from rich.console import Console, Group
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.progress import BarColumn, TextColumn, TimeRemainingColumn
from rich import box
from rich.style import Style
from rich.color import Color

from ..analysis.analyzer import AnomalyResult, AnalysisSummary
from ..analysis.anomaly_clusterer import AnomalyGroup


class TableRenderer:
    """基于 Rich 的彩色表格渲染器"""

    SEVERITY_STYLES = {
        "critical": "bold bright_red on red",
        "high": "bold red",
        "medium": "bold yellow",
        "low": "green",
        "info": "cyan",
    }

    LEVEL_STYLES = {
        "DEBUG": "dim cyan",
        "INFO": "white",
        "WARNING": "yellow",
        "WARN": "yellow",
        "ERROR": "bright_red",
        "CRITICAL": "bold bright_red",
        "FATAL": "bold bright_red",
        "TRACE": "dim",
    }

    def __init__(self, console: Optional[Console] = None, max_msg_width: int = 80):
        self.console = console or Console()
        self.max_msg_width = max_msg_width

    def severity_label(self, severity: float) -> str:
        if severity >= 0.8:
            return "严重"
        elif severity >= 0.6:
            return "高危"
        elif severity >= 0.3:
            return "中危"
        elif severity >= 0.1:
            return "低危"
        return "提示"

    def severity_style(self, severity: float) -> str:
        if severity >= 0.8:
            return self.SEVERITY_STYLES["critical"]
        elif severity >= 0.6:
            return self.SEVERITY_STYLES["high"]
        elif severity >= 0.3:
            return self.SEVERITY_STYLES["medium"]
        elif severity >= 0.1:
            return self.SEVERITY_STYLES["low"]
        return self.SEVERITY_STYLES["info"]

    def severity_bar(self, severity: float, width: int = 10) -> Text:
        filled = int(severity * width)
        bar = "█" * filled + "░" * (width - filled)
        style = self.severity_style(severity)
        return Text(bar, style=style)

    def format_message(self, message: str) -> str:
        message = message.replace("\n", " ").replace("\r", " ").strip()
        if len(message) > self.max_msg_width:
            return message[: self.max_msg_width - 3] + "..."
        return message

    def format_timestamp(self, entry) -> str:
        if entry.timestamp:
            try:
                return entry.timestamp.strftime("%m-%d %H:%M:%S")
            except Exception:
                return str(entry.timestamp)[:17]
        return "-"

    def render_anomalies(
        self,
        results: List[AnomalyResult],
        title: str = "异常日志检测结果",
        show_top: Optional[int] = None,
    ):
        if show_top:
            results = results[:show_top]

        if not results:
            self.console.print(
                Panel(
                    Text("✅ 未检测到异常日志条目", style="bold green", justify="center"),
                    title=title,
                    border_style="green",
                )
            )
            return

        table = Table(
            title=Text(f" {title} ", style="bold"),
            box=box.ROUNDED,
            show_lines=False,
            expand=False,
            highlight=True,
        )

        table.add_column("#", justify="right", style="dim", width=5, no_wrap=True)
        table.add_column("行号", justify="right", style="cyan", width=7, no_wrap=True)
        table.add_column("时间", style="magenta", width=16, no_wrap=True)
        table.add_column("级别", style="white", width=8, no_wrap=True, justify="center")
        table.add_column("严重度", style="white", width=12, no_wrap=True)
        table.add_column("异常分", justify="right", width=7, no_wrap=True)
        table.add_column("Z值", justify="right", width=6, no_wrap=True)
        table.add_column("日志内容", style="white", no_wrap=False)
        table.add_column("关键因素", style="white", no_wrap=False)

        for r in results:
            rank = f"[bold]{r.rank}[/]"
            line_no = f"[cyan]{r.entry.line_number}[/]"
            ts = self.format_timestamp(r.entry)
            level_style = self.LEVEL_STYLES.get(r.entry.level.upper(), "white")
            level = Text(r.entry.level.upper(), style=level_style)
            sev_bar = self.severity_bar(r.severity)
            sev_label = self.severity_label(r.severity)
            sev_col = Text.assemble(sev_bar, f" {sev_label}")
            score = f"[{self.severity_style(r.severity)}]{r.score:.3f}[/]"
            z_val = f"{r.z_value:+.2f}"
            msg = self.format_message(r.entry.message)
            factors_text = ", ".join(r.factors[:3]) if r.factors else "-"

            row_style = None
            if r.severity >= 0.8:
                row_style = Style(bgcolor="color(236)")
            elif r.severity >= 0.6:
                row_style = Style(bgcolor="color(237)")

            table.add_row(
                rank, line_no, ts, level, sev_col, score, z_val, msg, factors_text,
                style=row_style,
            )

        self.console.print(table)

    def render_root_causes(self, results: List[AnomalyResult]):
        all_causes: Dict[str, Dict[str, Any]] = {}
        for r in results:
            for cause in r.root_causes:
                desc = cause.get("description", "未知")
                if desc not in all_causes:
                    all_causes[desc] = {
                        "count": 0,
                        "type": cause.get("type", "unknown"),
                        "confidence_sum": 0.0,
                    }
                all_causes[desc]["count"] += 1
                all_causes[desc]["confidence_sum"] += cause.get("confidence", 0.0)

        if not all_causes:
            return

        sorted_causes = sorted(
            all_causes.items(),
            key=lambda x: (-x[1]["count"], -x[1]["confidence_sum"]),
        )[:8]

        table = Table(
            title=Text(" 🔍 根本原因预估 ", style="bold"),
            box=box.ROUNDED,
            show_lines=False,
        )

        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("根本原因描述", style="white")
        table.add_column("类型", style="cyan", width=10, justify="center")
        table.add_column("涉及日志", justify="right", style="yellow", width=8)
        table.add_column("置信度", width=12)

        for i, (desc, info) in enumerate(sorted_causes, 1):
            count = info["count"]
            ctype = info["type"]
            avg_conf = info["confidence_sum"] / max(1, count)
            conf_bar = self.severity_bar(avg_conf, width=8)
            conf_pct = f"{avg_conf * 100:.0f}%"
            conf_col = Text.assemble(conf_bar, f" {conf_pct}")

            type_style = {
                "level": "red",
                "pattern": "blue",
                "unknown": "dim",
            }.get(ctype, "white")

            table.add_row(
                f"[bold]{i}[/]",
                desc,
                Text(ctype, style=type_style),
                f"[yellow]{count}[/]",
                conf_col,
            )

        self.console.print(table)

    def render_summary(self, summary: AnalysisSummary):
        lines = []

        stat_line = Text.assemble(
            ("📊 分析摘要\n", "bold underline"),
            ("  处理日志行数: ", "bold"),
            (f"{summary.total_lines}\n", "cyan"),
            ("  成功解析: ", "bold"),
            (f"{summary.parsed_lines} ", "green"),
            (f"({summary.parsed_lines / max(1, summary.total_lines) * 100:.1f}%)\n", "dim"),
            ("  未解析行数: ", "bold"),
            (f"{summary.unparsed_lines}\n", "yellow"),
        )
        if summary.detected_encoding:
            stat_line.append(("  文件编码: ", "bold"))
            stat_line.append((f"{summary.detected_encoding}\n", "cyan"))
        if summary.decoding_error_lines:
            stat_line.append(("  解码错误行: ", "bold"))
            stat_line.append((f"{summary.decoding_error_lines}", "red"))
            stat_line.append(("  (已容错跳过，不影响分析)\n", "dim"))
        stat_line.append(("  滑动窗口数: ", "bold"))
        stat_line.append((f"{summary.total_windows}\n", "cyan"))
        stat_line.append(("  异常窗口数: ", "bold"))
        stat_line.append((f"{summary.anomalous_windows} ", "red"))
        stat_line.append((f"({summary.anomalous_windows / max(1, summary.total_windows) * 100:.1f}%)\n", "dim"))
        stat_line.append(("  异常条目总数: ", "bold"))
        stat_line.append((f"{summary.total_anomalies}", "bold red"))
        if summary.anomaly_groups:
            stat_line.append(("  → 聚合成 ", "dim"))
            stat_line.append((f"{summary.anomaly_groups}", "bold yellow"))
            stat_line.append((" 组\n", "dim"))
        else:
            stat_line.append(("\n\n", ""))
        lines.append(stat_line)

        if summary.by_level:
            level_text = Text("  按日志级别分布:\n", "bold")
            for level, count in sorted(summary.by_level.items()):
                style = self.LEVEL_STYLES.get(level, "white")
                level_text.append(f"    {level:<10}: ", style)
                level_text.append(f"{count}\n", "cyan")
            lines.append(level_text)

        if summary.by_severity:
            sev_labels = {
                "critical": ("严重", self.SEVERITY_STYLES["critical"]),
                "high": ("高危", self.SEVERITY_STYLES["high"]),
                "medium": ("中危", self.SEVERITY_STYLES["medium"]),
                "low": ("低危", self.SEVERITY_STYLES["low"]),
            }
            sev_text = Text("\n  按严重度分布:\n", "bold")
            for key, (label, style) in sev_labels.items():
                count = summary.by_severity.get(key, 0)
                sev_text.append(f"    {label:<6}: ", style)
                sev_text.append(f"{count}\n", "cyan")
            lines.append(sev_text)

        lines.append(Text(f"\n  ⏱  总耗时: {summary.processing_time:.2f}秒", "bold magenta"))

        panel = Panel(
            Group(*lines),
            title=" 📋 分析报告摘要 ",
            border_style="blue",
            padding=(1, 2),
        )
        self.console.print(panel)

    def render_windows_overview(self, windows_info: List[Dict[str, Any]]):
        if not windows_info:
            return

        anomalous = [w for w in windows_info if w.get("is_anomalous")]
        if not anomalous:
            return

        table = Table(
            title=Text(" 🪟 异常窗口概览 ", style="bold"),
            box=box.ROUNDED,
        )

        table.add_column("窗口ID", justify="right", style="cyan")
        table.add_column("起始行", justify="right")
        table.add_column("结束行", justify="right")
        table.add_column("日志数", justify="right")
        table.add_column("异常数", justify="right", style="red")
        table.add_column("异常率", justify="right")
        table.add_column("严重度", width=12)
        table.add_column("主导级别", justify="center")

        for w in anomalous[:15]:
            ratio_pct = f"{w.get('anomaly_ratio', 0) * 100:.1f}%"
            ratio_style = "red" if w["anomaly_ratio"] >= 0.5 else "yellow"
            sev_bar = self.severity_bar(w.get("severity", 0))
            dominant = w.get("dominant_level", "-")
            dom_style = self.LEVEL_STYLES.get(dominant, "white")

            table.add_row(
                str(w["window_id"]),
                str(w["start_line"]),
                str(w["end_line"]),
                str(w.get("n_total", "-")),
                f"[red]{w.get('n_anomaly', 0)}[/]",
                Text(ratio_pct, style=ratio_style),
                sev_bar,
                Text(dominant, style=dom_style),
            )

        self.console.print(table)

    def render_detailed_entry(self, result: AnomalyResult):
        entry = result.entry
        lines = []

        header = Text.assemble(
            (f"[#{result.rank}] ", "bold dim"),
            ("行号: ", "bold"),
            (f"{entry.line_number}", "cyan"),
            ("  窗口: ", "bold"),
            (f"W{result.window_id}[L{result.window_start_line}-L{result.window_end_line}]", "magenta"),
        )
        lines.append(header)

        if entry.timestamp:
            lines.append(Text.assemble(("时间: ", "bold"), (str(entry.timestamp), "magenta")))

        level_style = self.LEVEL_STYLES.get(entry.level.upper(), "white")
        lines.append(Text.assemble(
            ("级别: ", "bold"),
            (entry.level.upper(), level_style),
            ("    ", ""),
            ("来源: ", "bold"),
            (entry.source, "cyan"),
        ))

        sev_label = self.severity_label(result.severity)
        lines.append(Text.assemble(
            ("严重度: ", "bold"),
            (sev_label, self.severity_style(result.severity)),
            ("    异常分: ", "bold"),
            (f"{result.score:.4f}", "yellow"),
            ("    Z值: ", "bold"),
            (f"{result.z_value:+.3f}", "cyan"),
        ))

        sev_bar_full = self.severity_bar(result.severity, width=30)
        lines.append(sev_bar_full)

        lines.append(Text(""))
        lines.append(Text.assemble(("原始日志: ", "bold underline")))
        lines.append(Text(entry.raw_line.strip(), style="white"))

        if result.factors:
            lines.append(Text(""))
            lines.append(Text.assemble(("关键因素: ", "bold underline")))
            for f in result.factors:
                lines.append(Text(f"  • {f}", style="yellow"))

        if result.root_causes:
            lines.append(Text(""))
            lines.append(Text.assemble(("预估根因: ", "bold underline")))
            for c in result.root_causes[:5]:
                conf = c.get("confidence", 0)
                conf_pct = f"[{conf*100:.0f}%]"
                lines.append(Text(f"  • {c.get('description', c)} {conf_pct}", style="red"))

        panel = Panel(
            Group(*lines),
            title=" 📌 异常详情 ",
            border_style="red",
            padding=(1, 2),
        )
        self.console.print(panel)

    def export_results(
        self,
        results: List[AnomalyResult],
        summary: AnalysisSummary,
        output_path: str,
        fmt: str = "json",
    ):
        import json
        import csv

        data = {
            "summary": {
                "total_lines": summary.total_lines,
                "parsed_lines": summary.parsed_lines,
                "unparsed_lines": summary.unparsed_lines,
                "total_windows": summary.total_windows,
                "anomalous_windows": summary.anomalous_windows,
                "total_anomalies": summary.total_anomalies,
                "by_level": summary.by_level,
                "by_severity": summary.by_severity,
                "processing_time": summary.processing_time,
                "top_causes": summary.top_causes,
            },
            "anomalies": [
                {
                    "rank": r.rank,
                    "line_number": r.entry.line_number,
                    "timestamp": str(r.entry.timestamp) if r.entry.timestamp else None,
                    "level": r.entry.level,
                    "source": r.entry.source,
                    "severity": r.severity,
                    "score": r.score,
                    "z_value": r.z_value,
                    "is_anomaly": r.is_anomaly,
                    "factors": r.factors,
                    "window_id": r.window_id,
                    "window_range": [r.window_start_line, r.window_end_line],
                    "window_anomaly_ratio": r.window_anomaly_ratio,
                    "root_causes": r.root_causes,
                    "message": r.entry.message,
                    "raw_line": r.entry.raw_line,
                }
                for r in results
            ],
        }

        if fmt.lower() == "json":
            def _json_default(obj):
                import numpy as np
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, (np.bool_,)):
                    return bool(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                try:
                    return str(obj)
                except Exception:
                    return None
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
        elif fmt.lower() == "csv":
            with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "排名", "行号", "时间", "级别", "来源", "严重度",
                    "异常分", "Z值", "窗口ID", "窗口范围", "关键因素",
                    "根本原因", "日志内容",
                ])
                for r in results:
                    causes = "; ".join(c.get("description", "") for c in r.root_causes)
                    writer.writerow([
                        r.rank,
                        r.entry.line_number,
                        str(r.entry.timestamp) if r.entry.timestamp else "",
                        r.entry.level,
                        r.entry.source,
                        f"{r.severity:.2f}",
                        f"{r.score:.4f}",
                        f"{r.z_value:+.3f}",
                        r.window_id,
                        f"L{r.window_start_line}-L{r.window_end_line}",
                        "; ".join(r.factors),
                        causes,
                        r.entry.message,
                    ])
        else:
            raise ValueError(f"不支持的导出格式: {fmt}")

        self.console.print(
            f"[green]✅ 结果已导出到:[/green] [cyan]{output_path}[/cyan]"
        )

    def render_anomaly_groups(
        self,
        groups: List[AnomalyGroup],
        title: str = "异常聚类（按根因聚合）",
        show_top: Optional[int] = None,
        expand_group: Optional[int] = None,
    ):
        if not groups:
            self.console.print(
                Panel(
                    Text("✅ 未检测到异常聚类", style="bold green", justify="center"),
                    title=title,
                    border_style="green",
                )
            )
            return

        if show_top:
            groups = groups[:show_top]

        table = Table(
            title=Text(f" {title} ", style="bold"),
            box=box.ROUNDED,
            show_lines=False,
            expand=False,
            highlight=True,
        )

        table.add_column("组#", justify="right", style="dim cyan", width=5, no_wrap=True)
        table.add_column("次数", justify="right", style="bold yellow", width=6, no_wrap=True)
        table.add_column("级别", style="white", width=8, no_wrap=True, justify="center")
        table.add_column("严重度", style="white", width=12, no_wrap=True)
        table.add_column("行范围", style="magenta", width=14, no_wrap=True)
        table.add_column("典型日志模式", style="white", no_wrap=False)
        table.add_column("共性因素", style="white", no_wrap=False)

        for g in groups:
            level_style = self.LEVEL_STYLES.get(g.representative.entry.level.upper(), "white")
            level = Text(g.representative.entry.level.upper(), style=level_style)
            sev_bar = self.severity_bar(g.max_severity)
            sev_label = self.severity_label(g.max_severity)
            sev_col = Text.assemble(sev_bar, f" {sev_label}")
            line_range = f"L{g.line_range[0]}-L{g.line_range[1]}"
            pattern = self.format_message(g.pattern or g.representative.entry.message)
            common_factors = ", ".join(g.common_factors[:3]) if g.common_factors else "-"

            row_style = None
            if g.max_severity >= 0.8:
                row_style = Style(bgcolor="color(236)")
            elif g.max_severity >= 0.6:
                row_style = Style(bgcolor="color(237)")

            table.add_row(
                f"[bold cyan]{g.group_id}[/]",
                f"[bold yellow]{g.size}[/]",
                level,
                sev_col,
                line_range,
                pattern,
                common_factors,
                style=row_style,
            )

        self.console.print(table)

        if expand_group is not None and 1 <= expand_group <= len(groups):
            g = groups[expand_group - 1]
            self.console.print()
            self.render_group_detail(g)

    def render_group_detail(self, group: AnomalyGroup):
        lines = []
        lines.append(Text.assemble(
            (f"Group #{group.group_id}  ", "bold cyan"),
            (f"共 {group.size} 条异常  ", "white"),
            (f"[{self.severity_label(group.max_severity)}]", self.severity_style(group.max_severity)),
        ))
        lines.append(Text.assemble(("模式: ", "bold dim"), (group.pattern or "(未归纳)", "yellow")))
        lines.append(Text.assemble(("代表日志: ", "bold dim"), (self.format_message(group.representative.entry.message), "white")))
        if group.common_factors:
            lines.append(Text.assemble(("共性因素: ", "bold dim"), (", ".join(group.common_factors), "magenta")))
        lines.append(Text(""))

        sample_size = min(5, group.size)
        lines.append(Text(f"示例条目（最多 {sample_size} 条）：", "bold underline"))
        for i, m in enumerate(group.members[:sample_size], 1):
            lines.append(Text.assemble(
                (f"  {i}. ", "dim"),
                (f"L{m.entry.line_number}  ", "cyan"),
                (f"[{m.entry.level.upper()}] ", self.LEVEL_STYLES.get(m.entry.level.upper(), "white")),
                (self.format_message(m.entry.message), "white"),
            ))

        self.console.print(Panel(Group(*lines), title=f" 📌 异常组 #{group.group_id} 详情 ", border_style="yellow", padding=(1, 2)))

    def render_remediation_suggestions(self, suggestions: List[Dict[str, Any]]):
        if not suggestions:
            self.console.print(
                Panel(
                    Text("暂无匹配的修复建议", style="dim", justify="center"),
                    title="💡 修复建议",
                    border_style="dim",
                )
            )
            return

        lines = []
        for i, s in enumerate(suggestions, 1):
            lines.append(Text.assemble(
                (f"[{i}] ", "bold cyan"),
                (f"{s.get('title', '未命名建议')}", "bold white"),
                ("  匹配度: ", "dim"),
                (f"{s.get('confidence', 0)*100:.0f}%", "yellow"),
                ("  匹配组: ", "dim"),
                (f"#{s.get('group_id', '?')}", "cyan"),
            ))
            desc = s.get("description", "")
            if desc:
                lines.append(Text(f"    说明: {desc}", "dim"))
            steps = s.get("steps", [])
            if steps:
                lines.append(Text("    操作步骤:", "bold yellow"))
                for j, step in enumerate(steps, 1):
                    if isinstance(step, dict):
                        cmd = step.get("command", "")
                        note = step.get("note", "")
                        if cmd:
                            lines.append(Text(f"      {j}. $ {cmd}", "bold bright_green"))
                        if note:
                            lines.append(Text(f"         {note}", "dim"))
                    else:
                        lines.append(Text(f"      {j}. {step}", "white"))
            refs = s.get("references", [])
            if refs:
                lines.append(Text("    参考:", "dim"))
                for r in refs:
                    lines.append(Text(f"      • {r}", "dim italic"))
            lines.append(Text(""))

        self.console.print(Panel(Group(*lines), title=" 💡 修复与处置建议 ", border_style="green", padding=(1, 2)))

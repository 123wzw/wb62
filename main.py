#!/usr/bin/env python3
"""
Log Anomaly Detector - 日志异常检测命令行工具

基于滑动窗口 + TF-IDF + 异常检测算法，自动从海量日志中发现异常操作序列。
支持系统日志、Nginx 访问日志、自定义 App 日志等多种格式。
输出异常聚类（按根因聚合）和对应的修复建议。
"""
import argparse
import sys
import os
import io
import json

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from log_anomaly_detector.analysis import LogAnalyzer
from log_anomaly_detector.display import TableRenderer, ProgressBar
from log_anomaly_detector.remediation import RemediationEngine


def _make_console() -> Console:
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass
    return Console(
        force_terminal=None,
        color_system="auto",
        highlight=False,
        emoji_variant=None,
    )


def print_banner(console: Console):
    banner = Text(
        r"""
  _                  _    ___                        _            _           _
 | |    ___   __ _  | |  / _ \ _ __   ___ _ __ ___ | |_ ___   __| |_   _ ___| |_ ___ _ __
 | |   / _ \ / _` | | | | | | | '_ \ / _ \ '_ ` _ \| __/ _ \ / _` | | | / __| __/ _ \ '__|
 | |__| (_) | (_| | | | | |_| | | | |  __/ | | | | | || (_) | (_| | |_| \__ \ ||  __/ |
 |_____\___/ \__, | |_|  \___/|_| |_|\___|_| |_| |_|\__\___/ \__,_|\__,_|___/\__\___|_|
             |___/
                    Log Anomaly Detector v1.1 - 智能日志异常检测工具
""",
        style="bold cyan",
    )
    console.print(banner)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="日志异常检测工具 - 基于滑动窗口 + TF-IDF + 异常检测算法",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s -f access.log -t nginx
  %(prog)s -f /var/log/syslog -t syslog -c 0.08
  %(prog)s -f app.log -t app -w 100 -s 50 --export result.json
  %(prog)s -f server.log --top-groups 15 --kb my_rules.json --no-detail
""",
    )

    parser.add_argument("-f", "--file", required=True, help="日志文件路径")
    parser.add_argument(
        "-t", "--type",
        default="auto",
        choices=["auto", "nginx", "syslog", "system", "app"],
        help="日志格式类型 (默认: auto 自动识别)",
    )
    parser.add_argument(
        "-e", "--encoding",
        default="auto",
        help="文件编码 (默认: auto 自动检测; 可选 utf-8/gbk/gb2312/latin-1 等)",
    )
    parser.add_argument("-w", "--window-size", type=int, default=50, help="滑动窗口大小 (默认: 50)")
    parser.add_argument("-s", "--step-size", type=int, default=25, help="滑动步长 (默认: 25)")
    parser.add_argument(
        "-c", "--contamination", type=float, default=0.05,
        help="预估异常比例 (默认: 0.05，即 5%%)",
    )
    parser.add_argument(
        "--method",
        default="combined",
        choices=["isolation_forest", "local_outlier_factor", "z_score", "combined"],
        help="异常检测算法 (默认: combined 综合)",
    )

    parser.add_argument(
        "--no-cluster", action="store_true",
        help="关闭异常聚类聚合（逐条显示）",
    )
    parser.add_argument(
        "--cluster-sim", type=float, default=0.6,
        help="聚类相似度阈值 0~1 (默认: 0.6, 越大越严格)",
    )
    parser.add_argument(
        "--top-groups", type=int, default=15,
        help="显示 Top N 个异常组 (默认: 15)",
    )
    parser.add_argument(
        "--top-anomalies", type=int, default=0,
        help="额外显示 Top N 条单条异常（默认不显示，关闭聚类时默认30）",
    )
    parser.add_argument(
        "--min-severity", type=float, default=0.0,
        help="最低严重度阈值 (0.0-1.0, 默认: 0.0)",
    )
    parser.add_argument(
        "--expand-group", type=int, metavar="GROUP_ID",
        help="显示指定组编号的详细条目",
    )

    parser.add_argument("--export", metavar="FILE", help="导出结果到文件 (.json 或 .csv)")
    parser.add_argument("--export-fmt", default="json", choices=["json", "csv"], help="导出格式")
    parser.add_argument("--detail", type=int, metavar="RANK", help="显示指定排名单条异常的详细信息")
    parser.add_argument("--no-progress", action="store_true", help="不显示进度条")
    parser.add_argument("--max-features", type=int, default=5000, help="TF-IDF 最大特征数 (默认: 5000)")
    parser.add_argument("--window-threshold", type=float, default=0.25, help="窗口异常率阈值 (默认: 0.25)")
    parser.add_argument("--sample-size", type=int, default=5000, help="模型训练采样条数 (默认: 5000)")
    parser.add_argument("--tail", type=int, metavar="N", help="仅分析文件最后 N 行")
    parser.add_argument("--list-formats", action="store_true", help="列出支持的日志格式说明")

    parser.add_argument(
        "--kb", "--knowledge-base",
        metavar="FILE",
        dest="knowledge_base",
        help="自定义修复建议知识库 JSON 路径（默认使用内置）",
    )
    parser.add_argument(
        "--min-suggestion-confidence", type=float, default=0.25,
        help="修复建议最低匹配度 0~1 (默认: 0.25)",
    )
    parser.add_argument(
        "--no-suggestions", action="store_true",
        help="不输出修复建议",
    )
    parser.add_argument(
        "--no-detail", action="store_true",
        help="不输出单条异常详情（仅输出摘要/组/建议）",
    )

    return parser.parse_args()


def print_format_help(console: Console):
    help_text = Text()
    help_text.append("支持的日志格式:\n\n", "bold underline")
    formats = [
        ("nginx", "Nginx 访问日志",
         '$remote_addr - $remote_user [$time_local] "$request" $status $body_bytes_sent ...'),
        ("syslog", "Linux/Unix 系统日志 (syslog/rsyslog)",
         'Mar 15 10:30:45 hostname process[pid]: message ...'),
        ("app", "通用应用日志",
         '2024-01-15 10:30:45 [ERROR] LoggerName: message ...'),
        ("auto", "自动识别（依次尝试 nginx → syslog → app）",
         "根据内容特征自动匹配"),
    ]
    for name, desc, example in formats:
        help_text.append(f"  {name:<10} ", "bold cyan")
        help_text.append(f"{desc}\n", "white")
        help_text.append(f"               示例: ", "dim")
        help_text.append(f"{example}\n\n", "yellow")
    console.print(Panel(help_text, title="日志格式说明", border_style="cyan"))


def main():
    console = _make_console()
    args = parse_args()

    if args.list_formats:
        print_banner(console)
        print_format_help(console)
        return 0

    if not os.path.isfile(args.file):
        console.print(f"[bold red]错误:[/bold red] 文件不存在: {args.file}")
        return 1

    if args.contamination <= 0 or args.contamination >= 1:
        console.print("[bold red]错误:[/bold red] contamination 必须在 (0, 1) 之间")
        return 1

    print_banner(console)

    from rich.table import Table
    from rich import box
    info_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    info_lines = [
        Text.assemble(("文件: ", "bold"), (args.file, "cyan")),
        Text.assemble(("格式: ", "bold"), (args.type, "cyan")),
        Text.assemble(("编码: ", "bold"), (args.encoding, "cyan")),
        Text.assemble(("窗口: ", "bold"), (f"{args.window_size} / 步长 {args.step_size}", "cyan")),
        Text.assemble(("异常率: ", "bold"), (f"{args.contamination*100:.1f}%", "cyan")),
        Text.assemble(("算法: ", "bold"), (args.method, "cyan")),
        Text.assemble(("聚类: ", "bold"), ("关闭" if args.no_cluster else f"相似度阈值 {args.cluster_sim}", "cyan")),
    ]
    if args.tail:
        info_lines.append(Text.assemble(("只分析最后: ", "bold"), (f"{args.tail} 行", "yellow")))
    if args.export:
        info_lines.append(Text.assemble(("导出到: ", "bold"), (args.export, "green")))
    if args.knowledge_base:
        info_lines.append(Text.assemble(("知识库: ", "bold"), (args.knowledge_base, "green")))

    for line in info_lines:
        info_table.add_row(line)
    console.print(Panel(info_table, title="配置参数", border_style="blue"))

    enable_clustering = not args.no_cluster
    analyzer = LogAnalyzer(
        log_type=args.type,
        window_size=args.window_size,
        step_size=args.step_size,
        contamination=args.contamination,
        max_features=args.max_features,
        detection_method=args.method,
        window_anomaly_threshold=args.window_threshold,
        sample_size_for_training=args.sample_size,
        encoding=args.encoding,
        cluster_similarity=args.cluster_sim,
        enable_clustering=enable_clustering,
    )

    renderer = TableRenderer(console=console)

    try:
        if args.tail:
            from log_anomaly_detector.preprocessing import StreamLogReader
            reader = StreamLogReader(log_type=args.type, encoding=args.encoding)
            tailed_entries = reader.tail(args.file, n=args.tail)
            temp_file = args.file + ".tail_tmp.log"
            with open(temp_file, "w", encoding="utf-8") as f:
                for entry in tailed_entries:
                    f.write(entry.raw_line.rstrip("\n") + "\n")
            target_file = temp_file
        else:
            target_file = args.file

        progress = None
        callback = None

        if not args.no_progress:
            progress = ProgressBar(console=console)

        def do_analysis():
            return analyzer.analyze_file(target_file, progress_callback=callback)

        if progress:
            with progress as pb:
                pb.start("初始化分析器...", total=100)
                callback = pb.progress_callback
                results, summary, groups = do_analysis()
                pb.step("分析完成，整理结果...", total=100)
                pb.update(100, 100, "分析完成")
        else:
            results, summary, groups = do_analysis()

        console.print()
        renderer.render_summary(summary)
        console.print()

        top_results = analyzer.get_top_anomalies(
            results,
            top_n=max(args.top_anomalies, (30 if args.no_cluster else 0)),
            min_severity=args.min_severity,
        )

        remediation_suggestions = []
        if enable_clustering and groups:
            renderer.render_anomaly_groups(
                groups,
                title=f"异常聚类（{summary.anomaly_groups} 组，共 {summary.total_anomalies} 条）",
                show_top=args.top_groups,
                expand_group=args.expand_group,
            )
            console.print()

            if not args.no_suggestions:
                engine = RemediationEngine(
                    knowledge_base_path=args.knowledge_base,
                    min_confidence=args.min_suggestion_confidence,
                )
                remediation_suggestions = engine.suggest(groups, top_per_group=2)
                renderer.render_remediation_suggestions(remediation_suggestions)
                console.print()

        if not args.no_detail and top_results:
            renderer.render_root_causes(top_results)
            console.print()
            renderer.render_anomalies(
                top_results,
                title=f"Top {len(top_results)} 异常日志 (按严重度排序)",
            )

        if args.detail and 1 <= args.detail <= len(results):
            console.print()
            renderer.render_detailed_entry(results[args.detail - 1])

        if args.export:
            fmt = args.export_fmt
            if args.export.lower().endswith(".csv"):
                fmt = "csv"
            export_data = {
                "results": results,
                "summary": summary,
                "groups": groups,
                "suggestions": remediation_suggestions,
            }
            renderer.export_results(results, summary, args.export, fmt=fmt)

        if args.tail and 'temp_file' in locals() and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except Exception:
                pass

        return 0

    except KeyboardInterrupt:
        console.print("\n[bold yellow]用户中断[/bold yellow]")
        return 130
    except Exception as e:
        console.print(f"[bold red]运行时错误:[/bold red] {e}")
        import traceback
        console.print(Panel(
            Text(traceback.format_exc(), style="red"),
            title="详细错误信息",
            border_style="red",
        ))
        return 1


if __name__ == "__main__":
    sys.exit(main())

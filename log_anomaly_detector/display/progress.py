from typing import Optional
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    TaskProgressColumn,
    MofNCompleteColumn,
)


class ProgressBar:
    """带多阶段切换的实时进度条"""

    def __init__(self, console: Optional[Console] = None):
        self.console = console or Console()
        self._progress: Optional[Progress] = None
        self._task_id = None

    def __enter__(self):
        self._progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold cyan]{task.description}", markup=True),
            BarColumn(
                bar_width=None,
                complete_style="bold green",
                finished_style="bold green",
                pulse_style="dim blue",
            ),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("ETA:", style="dim"),
            TimeRemainingColumn(),
            console=self.console,
            transient=False,
            refresh_per_second=4,
        )
        self._progress.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._progress:
            if self._task_id is not None:
                try:
                    task = self._progress.tasks[self._task_id]
                    self._progress.update(
                        self._task_id,
                        completed=task.total if task.total else 100,
                        total=task.total if task.total else 100,
                    )
                except Exception:
                    pass
            self._progress.stop()

    def start(self, description: str, total: int = 100):
        if self._progress:
            if self._task_id is None:
                self._task_id = self._progress.add_task(description, total=total)
            else:
                self._progress.reset(self._task_id, total=total, description=description)

    def update(self, current: int, total: Optional[int] = None, description: Optional[str] = None):
        if self._progress and self._task_id is not None:
            kwargs = {"completed": current}
            if total is not None:
                kwargs["total"] = total
            if description:
                kwargs["description"] = description
            try:
                self._progress.update(self._task_id, **kwargs)
            except Exception:
                pass

    def step(self, description: str, total: Optional[int] = None):
        if self._progress and self._task_id is not None:
            self.update(0, total=total or self._progress.tasks[self._task_id].total or 100, description=description)

    def progress_callback(self, stage: str, *args):
        if stage == "step":
            self.step(args[0] if args else "")
        elif stage == "progress":
            current = args[0] if len(args) > 0 else 0
            total = args[1] if len(args) > 1 else 100
            pct = args[2] if len(args) > 2 else None
            desc = args[3] if len(args) > 3 else None
            self.update(
                current if pct is None else max(0, min(int(pct), 100)),
                total=total if pct is None else 100,
                description=desc,
            )

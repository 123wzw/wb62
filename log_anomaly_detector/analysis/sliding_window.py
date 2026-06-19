from collections import deque
from typing import List, Iterator, Deque, Optional, Callable, Any, Tuple
from dataclasses import dataclass


@dataclass
class Window:
    """滑动窗口数据结构"""
    id: int
    start_line: int
    end_line: int
    items: List[Any]
    size: int

    def __len__(self) -> int:
        return len(self.items)


class SlidingWindow:
    """滑动窗口生成器，支持按数量或按时间窗口"""

    def __init__(
        self,
        window_size: int = 50,
        step_size: int = 25,
        time_window_seconds: Optional[float] = None,
    ):
        if window_size <= 0:
            raise ValueError("window_size 必须大于 0")
        if step_size <= 0:
            raise ValueError("step_size 必须大于 0")
        if step_size > window_size:
            raise ValueError("step_size 不能大于 window_size")

        self.window_size = window_size
        self.step_size = step_size
        self.time_window_seconds = time_window_seconds

    def generate(self, items: Iterator[Any]) -> Iterator[Window]:
        """基于固定数量的滑动窗口"""
        buffer: Deque[Tuple[int, Any]] = deque()
        window_id = 0
        items_since_last_window = 0

        for global_idx, item in enumerate(items):
            buffer.append((global_idx, item))

            if len(buffer) >= self.window_size:
                while len(buffer) >= self.window_size:
                    window_id += 1
                    window_items = list(buffer)
                    start_line = window_items[0][0] + 1
                    end_line = window_items[-1][0] + 1
                    yield Window(
                        id=window_id,
                        start_line=start_line,
                        end_line=end_line,
                        items=[x[1] for x in window_items],
                        size=self.window_size,
                    )
                    for _ in range(self.step_size):
                        if buffer:
                            buffer.popleft()

        if buffer:
            window_id += 1
            window_items = list(buffer)
            start_line = window_items[0][0] + 1
            end_line = window_items[-1][0] + 1
            yield Window(
                id=window_id,
                start_line=start_line,
                end_line=end_line,
                items=[x[1] for x in window_items],
                size=len(window_items),
            )

    def generate_with_lines(
        self, items: Iterator[Any]
    ) -> Iterator[Tuple[Window, List[int]]]:
        """生成窗口同时返回原始行号列表"""
        for window in self.generate(items):
            line_numbers = list(range(window.start_line, window.end_line + 1))
            yield window, line_numbers

    def process_batches(
        self,
        items: Iterator[Any],
        processor: Callable[[Window], Any],
    ) -> Iterator[Any]:
        """对每个窗口应用处理函数并返回结果"""
        for window in self.generate(items):
            result = processor(window)
            yield result

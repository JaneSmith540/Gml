"""评估结果的读写入口。"""

from .load import load_report
from .save import save_report

__all__ = ["save_report", "load_report"]

"""表格工件的读写入口。"""

from .load import load_data
from .save import save_data

__all__ = ["save_data", "load_data"]

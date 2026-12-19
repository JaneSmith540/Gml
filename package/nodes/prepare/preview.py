"""两张特征表各自分页，目标列与处理规则不进入表格。"""

from package.shared.preprocessing import Prepared
from package.shared.table_preview import preview as table_preview


def summary(result: Prepared) -> str:
    return f"{result.train.height:,} 行 · {result.train.width:,} 个特征"


def preview(result: Prepared, offset=0, limit=25) -> dict:
    return {
        "summary": summary(result),
        "target": result.target,
        "train": table_preview(result.train, offset, limit),
        "valid": table_preview(result.valid, offset, limit)
        if result.valid is not None
        else None,
    }

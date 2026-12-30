"""两张特征表各自分页，目标列与处理规则不进入表格。"""

from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.table_preview import preview as table_preview


def summary(result: Prepared | Preprocessor) -> str:
    if isinstance(result, Preprocessor):
        return f"{len(result.steps)} 步 · {len(result.columns):,} 个特征"
    return f"{result.train.height:,} 行 · {result.train.width:,} 个特征"


def preview(result: Prepared | Preprocessor, offset=0, limit=25) -> dict:
    if isinstance(result, Preprocessor):
        return {
            "summary": summary(result),
            "target": result.target,
            "rows": result.train_rows,
            "columns": result.columns,
            "steps": len(result.steps),
        }
    fills = result.input_fills
    return {
        "summary": summary(result),
        "target": result.target,
        "train": table_preview(
            result.train, offset, limit, source=result.data, fills=fills
        ),
        "valid": table_preview(
            result.valid, offset, limit, source=result.other, fills=fills
        )
        if result.valid is not None
        else None,
    }

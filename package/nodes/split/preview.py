"""显示两张切片的总行数和当前页。"""

from package.shared.table_preview import preview as table_preview

from .execute import Split


def summary(result: Split) -> str:
    return f"切片一 {result.first.height:,} 行 · 切片二 {result.second.height:,} 行"


def preview(result: Split, offset: int = 0, limit: int = 25) -> dict:
    return {
        "summary": summary(result),
        "first": table_preview(result.first, offset, limit),
        "second": table_preview(result.second, offset, limit),
    }

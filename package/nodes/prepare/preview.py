"""两张特征表各自分页，目标列与处理规则不进入表格。"""

from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.table_preview import display_value, preview as table_preview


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
    origins = result.original_columns

    def page(frame, source):
        view = table_preview(frame, offset, limit, source=source, fills=fills)
        if origins:
            # 每个原列只传一次，多个独热特征共用原值。
            names = list(dict.fromkeys(origins[key] for key in frame.columns))
            indices = {name: i for i, name in enumerate(names)}
            view["before"] = {
                "names": names,
                "indices": [indices[origins[key]] for key in frame.columns],
                "rows": [
                    [display_value(value) for value in row]
                    for row in source.slice(offset, limit)[names].iter_rows()
                ],
            }
        return view

    return {
        "summary": summary(result),
        "target": result.target,
        "train": page(result.train, result.data),
        "valid": page(result.valid, result.other) if result.valid is not None else None,
    }

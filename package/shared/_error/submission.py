"""提交表检查。错误只显示列名和从 1 开始的数据行号，不回显编号或预测值。"""

import polars as pl

from .base import GmlError


_LABEL = {"data": "提交表", "template": "模板"}


def check_table(frame, port, id_column):
    if not isinstance(frame, pl.DataFrame) or not frame.width or not frame.height:
        raise GmlError(
            "EMPTY_SUBMISSION", f"请接入至少有一行数据的{_LABEL[port]}。", port=port
        )
    if not isinstance(id_column, str):
        raise GmlError(
            "INVALID_ID_COLUMN",
            f"请从{_LABEL[port]}选择已有的编号列，或留空。",
            port=port,
            field="id_column",
        )
    if id_column and id_column not in frame:
        raise GmlError(
            "MISSING_ID_COLUMN",
            f"{_LABEL[port]}缺少编号列「{id_column}」。请核对列名。",
            port=port,
            field="id_column",
            details={"column": id_column},
        )
    if port == "data" and id_column and frame.width == 1:
        raise GmlError(
            "MISSING_PREDICTIONS", "提交表只有编号，请至少保留一列预测结果。", port=port
        )


def check_template(data, template):
    if data.height != template.height:
        raise GmlError(
            "ROW_COUNT_MISMATCH",
            f"提交表有 {data.height} 行，模板有 {template.height} 行。请核对数据行数。",
            port="template",
            details={"actual": data.height, "expected": template.height},
        )
    actual, expected = set(data.columns), set(template.columns)
    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        reasons = []
        if missing:
            reasons.append("缺少列「" + "」、「".join(missing) + "」")
        if extra:
            reasons.append("多出列「" + "」、「".join(extra) + "」")
        raise GmlError(
            "COLUMN_MISMATCH",
            "提交表" + "，".join(reasons) + "。请按模板选列或改名。",
            port="data",
            details={"missing": missing, "extra": extra},
        )


def check_probabilities(data, names, id_column):
    if not isinstance(names, (list, tuple)) or any(
        not isinstance(name, str) or name == id_column or name not in data
        for name in names
    ):
        raise GmlError(
            "INVALID_PROBABILITY_COLUMNS",
            "请选择提交表中已有的概率列，不能选择编号列。",
            port="data",
            field="probability_columns",
        )


def check_values(values, port, *, is_id=False, probability=False):
    dtype, name = values.dtype, values.name
    # 某些列方法会把形如 ^x$ 的名称当成正则表达式。
    values = values.alias("value")
    field = "id_column" if is_id else "probability_columns" if probability else None
    if dtype.is_nested() or dtype in (pl.Object, pl.Binary, pl.Duration):
        raise GmlError(
            "INVALID_SUBMISSION_TYPE",
            f"{_LABEL[port]}的「{name}」列无法写入 CSV，请先转成数字或文本。",
            port=port,
            field=field,
            details={"column": name},
        )
    invalid = values.is_null()
    if dtype.is_float():
        invalid |= ~values.is_finite()
    elif dtype in (pl.String, pl.Categorical, pl.Enum):
        text = values.cast(pl.String).str.strip_chars()
        invalid |= text == ""
        if not is_id:
            invalid |= text.str.contains(r"(?i)^[+-]?(nan|inf(inity)?)$")

    if probability:
        if not dtype.is_numeric() and not invalid.all():
            raise GmlError(
                "INVALID_PROBABILITY_TYPE",
                f"概率列「{name}」需要 0 到 1 之间的数字。",
                port=port,
                field=field,
                details={"column": name},
            )
        if dtype.is_numeric():
            invalid |= (values < 0) | (values > 1)
    if invalid.any():
        row = invalid.arg_max() + 1
        reason = "需要 0 到 1 之间的数字" if probability else "有空值、NaN 或无穷大"
        raise GmlError(
            "INVALID_SUBMISSION_VALUE",
            f"{_LABEL[port]}第 {row} 行「{name}」列{reason}，请检查这一行。",
            port=port,
            field=field,
            details={"column": name, "row": row},
        )


def check_unique(keys, port):
    repeated = ~keys.alias("key").is_first_distinct()
    if repeated.any():
        row = repeated.arg_max() + 1
        raise GmlError(
            "DUPLICATE_ID",
            f"{_LABEL[port]}第 {row} 行「{keys.name}」列的编号重复。请确保每行的编号唯一。",
            port=port,
            field="id_column",
            details={"column": keys.name, "row": row},
        )


def check_match(order, id_column):
    if order.null_count():
        row = order.is_null().arg_max() + 1
        raise GmlError(
            "SUBMISSION_ID_MISMATCH",
            f"模板第 {row} 行「{id_column}」列的编号在提交表中不存在。请核对编号和前导零。",
            port="template",
            field="id_column",
            details={"column": id_column, "row": row},
        )

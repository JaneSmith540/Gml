"""检查特征设置，标出输入表、列名和无法执行的处理步骤。"""

import ast
from contextlib import contextmanager
from io import BytesIO

import polars as pl

from .base import GmlError


NUMERIC_FILLS = ("median", "mean", "zero", "keep")
CATEGORY_FILLS = ("most_frequent", "constant", "keep")


def check_options(numeric, categorical, standardize, minmax):
    if numeric not in NUMERIC_FILLS:
        raise GmlError(
            "INVALID_NUMERIC_FILL",
            "数值可用中位数、平均数或 0 填补，也可不填补。",
            field="numeric",
        )
    if categorical not in CATEGORY_FILLS:
        raise GmlError(
            "INVALID_CATEGORY_FILL",
            "类别列可以填入最常见的类别、单独作为一类，或选择「无」保留缺失值。",
            field="categorical",
        )
    for name, value, label in (
        ("standardize", standardize, "标准化"),
        ("minmax", minmax, "缩放"),
    ):
        if type(value) is not bool:
            raise GmlError(
                "INVALID_BOOLEAN", f"请将「{label}」设为开启或关闭。", field=name
            )


def column_rules(rules, numbers, categories):
    def invalid(message):
        raise GmlError("INVALID_COLUMN_RULE", message, field="column_rules")

    if rules is None:
        return {}
    if not isinstance(rules, dict):
        invalid("请用列名和对应的处理方式填写「按列设置」。")
    numeric = set(numbers)
    features = numeric.union(categories)
    for name, rule in rules.items():
        if name not in features:
            invalid(f"「{name}」不在可用特征中，请核对列名、目标列和忽略的列。")
        if not isinstance(rule, dict) or rule.keys() - {"fill", "scaling", "formula"}:
            invalid(f"请为「{name}」设置填补方式或标准化方法。")
        if name not in numeric:
            if (
                rule.keys() - {"fill"}
                or rule.get("fill", "constant") not in CATEGORY_FILLS
            ):
                invalid(
                    f"「{name}」是类别列，请选择「最常见的类别」「单独作为一类」或「无」。"
                )
            continue
        if "fill" in rule and rule["fill"] not in NUMERIC_FILLS:
            invalid(f"「{name}」是数值列，请选择数值填补方式。")
        if "scaling" in rule and rule["scaling"] not in ("zscore", "minmax", "none"):
            invalid(f"请检查「{name}」的标准化方法。")
        if "formula" in rule and (
            "scaling" in rule or not isinstance(rule["formula"], str)
        ):
            invalid(f"请为「{name}」填写一条公式，或选择一种标准化方法。")
    return {name: rule.copy() for name, rule in rules.items()}


def check_scale_data(name, values):
    if values.is_nan().fill_null(True).all():
        raise GmlError(
            "EMPTY_SCALING_COLUMN",
            f"「{name}」整列缺失，无法学习标准化参数。请填补缺失值，或将标准化设为「无」。",
            field="column_rules",
        )


def check_formula_columns(formula, numbers):
    if formula is not None and not isinstance(formula, str):
        invalid_formula("请填写标准化公式，例如 (x - mean) / std。")
    if formula is not None and not numbers:
        raise GmlError(
            "NO_NUMERIC_FEATURES",
            "没有可应用标准化公式的数值列。请保留至少一列数值特征，或将「标准化方法」设为「无」。",
            field="formula",
        )


def invalid_formula(message):
    raise GmlError("INVALID_SCALING_FORMULA", message, field="formula")


@contextmanager
def column_formula(column):
    try:
        yield
    except GmlError as exc:
        if column is None:
            raise
        raise GmlError(
            exc.code, f"请检查「{column}」的公式。{exc.message}", field="column_rules"
        ) from exc


def parse_formula(text, statistics):
    if not isinstance(text, str) or not text.strip() or len(text) > 256:
        invalid_formula("请填写不超过 256 个字符的标准化公式，例如 (x - mean) / std。")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        invalid_formula(
            "无法读取标准化公式，请检查括号和运算符，例如 (x - mean) / std。"
        )
    nodes = list(ast.walk(tree))
    if len(nodes) > 80:
        invalid_formula("标准化公式过于复杂，请减少运算步骤。")
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    if "x" not in names or names.difference(statistics, {"x"}):
        invalid_formula(
            "标准化公式需要包含 x，统计量可用 mean、std、min、max 和 median。"
        )
    return tree.body, names


@contextmanager
def calculating_formula():
    try:
        yield
    except ArithmeticError:
        invalid_formula(
            "标准化公式出现除零或溢出，请检查分母和数值范围。常量列的 std 为 0。"
        )


def valid_labels(labels):
    return (
        isinstance(labels, (tuple, list))
        and len(labels) >= 2
        and all(isinstance(name, str) and name.strip() for name in labels)
        and len(set(labels)) == len(labels)
    )


def check_labels(labels, *, field="target"):
    if not valid_labels(labels):
        raise GmlError(
            "INVALID_LABEL_COLUMNS", "请选择至少两个不同的目标列。", field=field
        )


def check_indicators(frame, labels, *, port="data"):
    """多标签允许全零行。某一折也可能只有一种取值。"""
    for name in labels:
        col = frame[name]
        if col.null_count() or not (
            col.dtype == pl.Boolean
            or (col.dtype.is_numeric() and ((col == 0) | (col == 1)).all())
        ):
            raise GmlError(
                "INVALID_LABEL_VALUES",
                f"「{name}」只能包含 0 和 1 或布尔值，不能有缺失值。",
                port=port,
            )


def check_numeric_targets(frame, labels, *, port="data"):
    for name in labels:
        col = frame[name]
        if (
            not col.dtype.is_numeric()
            or col.null_count()
            or (col.dtype.is_float() and not col.is_finite().all())
        ):
            raise GmlError(
                "INVALID_NUMERIC_TARGET",
                f"多目标回归要求「{name}」为数值列，不能包含缺失值、无穷值或 NaN。",
                port=port,
            )


def _target_column(data, target, previous):
    if not isinstance(data, pl.DataFrame) or not data.height:
        raise GmlError(
            "EXPECTED_TABLE", "请接入有数据行的表格或已处理的特征。", port="data"
        )
    if isinstance(target, list):
        check_labels(target)
        target = target.copy()
        missing = [name for name in target if name not in data]
        if missing:
            raise GmlError(
                "INVALID_TARGET_COLUMN",
                f"第一张表中找不到目标列「{'」、「'.join(missing)}」。",
                field="target",
            )
    elif not isinstance(target, str) or (target and target not in data.columns):
        raise GmlError(
            "INVALID_TARGET_COLUMN", "请从第一张表中选择目标列。", field="target"
        )
    if previous and target and target != previous.target:
        raise GmlError(
            "TARGET_CHANGED",
            "请在第一块「处理特征」或「提取特征」中修改目标列，避免将答案当作特征。",
            field="target",
        )
    if previous:
        target = previous.target
    elif not target:
        target = getattr(data, "target", "") or ("target" if "target" in data else "")
    return target


def input_target(data, target, inputs):
    target = _target_column(data, target, None)
    if not inputs:
        raise GmlError(
            "MISSING_FEATURE_INPUT", "请至少选择一列图片或文本。", field="image_column"
        )
    targets = target if isinstance(target, list) else [target]
    for field, column in inputs.items():
        modality = field.removesuffix("_column")
        label = "图片" if modality == "image" else "文本"
        if not isinstance(column, str) or not column or column not in data:
            raise GmlError(
                f"INVALID_{modality.upper()}_COLUMN",
                f"请从训练表中选择一列{label}。",
                field=field,
            )
        if column in targets:
            raise GmlError(
                f"{modality.upper()}_IS_TARGET",
                f"{label}列和目标列必须不同。",
                field=field,
            )
    if len(set(inputs.values())) != len(inputs):
        raise GmlError(
            "DUPLICATE_INPUT_COLUMN", "图片列和文本列必须不同。", field="text_column"
        )
    return target


def check_images(frame, name, port):
    _check_columns(frame, [name], port)
    if frame[name].dtype != pl.Binary:
        raise GmlError(
            "INVALID_IMAGE_COLUMN",
            f"「{name}」需要保存 JPEG 或 PNG 图片内容。请读取图片 ZIP 并选择「图片」列。",
            port=port,
        )


@contextmanager
def open_image(value, name, row, port):
    """只从本行字节读取，在解码像素前限制尺寸。"""
    from PIL import Image

    try:
        if not value or len(value) > 16 * 1024**2:
            raise ValueError
        with Image.open(BytesIO(value), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 16_000_000:
                raise GmlError(
                    "IMAGE_TOO_MANY_PIXELS",
                    f"「{name}」第 {row} 行的图片超过 1600 万像素，请缩小后再试。",
                    port=port,
                )
            yield image
    except GmlError:
        raise
    except (
        Image.DecompressionBombError,
        OSError,
        ValueError,
        SyntaxError,
        OverflowError,
    ) as exc:
        raise GmlError(
            "INVALID_IMAGE",
            f"无法读取「{name}」第 {row} 行的图片。请使用不超过 16 MiB 的有效 JPEG 或 PNG 文件。",
            port=port,
        ) from exc


def check_text(frame, name, port):
    check_frame(frame, [name], port)
    column = frame[name]
    if (
        column.dtype != pl.String
        or column.null_count()
        or column.str.strip_chars().eq("").any()
    ):
        raise GmlError(
            "INVALID_TEXT",
            f"「{name}」应为文本列。请补齐缺失的文本，或去掉空白行。",
            port=port,
        )


def feature_names(data, target, exclude, previous):
    target = _target_column(data, target, previous)
    if not isinstance(exclude, str):
        raise GmlError("INVALID_EXCLUDE", "请用逗号分隔要忽略的列名。", field="exclude")
    available = previous.train.columns if previous else data.columns
    ignored = {
        name.strip() for name in exclude.replace("，", ",").split(",") if name.strip()
    }
    missing = sorted(ignored.difference(available))
    if missing:
        raise GmlError(
            "MISSING_COLUMNS",
            f"请核对忽略的列，找不到「{'」、「'.join(missing)}」。",
            field="exclude",
            details={"missing": missing},
        )
    ignored.update(target if isinstance(target, list) else [target])
    names = [name for name in available if name not in ignored]
    if not names:
        raise GmlError(
            "NO_FEATURES", "除目标列和忽略的列外，请至少保留一列特征。", field="exclude"
        )
    return target, names


def _check_columns(frame, names, port):
    if not isinstance(frame, pl.DataFrame):
        raise GmlError("EXPECTED_TABLE", "请接入需要处理的数据表。", port=port)
    missing = [name for name in names if name not in frame]
    if missing:
        raise GmlError(
            "MISSING_COLUMNS",
            f"表格缺少特征列「{'」、「'.join(missing)}」。请核对列名。",
            port=port,
            details={"missing": missing},
        )


def check_frame(frame, names, port):
    _check_columns(frame, names, port)
    for name in names:
        dtype = frame[name].dtype
        if dtype.is_nested() or dtype in (pl.Object, pl.Binary):
            raise GmlError(
                "INVALID_FEATURE_TYPE",
                f"请将「{name}」拆成数字或文本列，或将它加入忽略的列。",
                port=port,
            )


def check_size(width, rows, *, port=None):
    if width * rows > 20_000_000:
        if port:
            raise GmlError(
                "FEATURE_TABLE_TOO_LARGE",
                f"特征表有 {rows} 行、{width} 列，超过 2000 万个单元格。请减少输入行数。",
                port=port,
            )
        raise GmlError(
            "FEATURE_TABLE_TOO_LARGE",
            f"处理后有 {width} 列，展开为表格需要过多内存。请忽略编号或自由文本，或合并低频类别。",
            field="exclude",
            details={"columns": width, "rows": rows},
        )


@contextmanager
def transforming(port):
    try:
        yield
    except GmlError:
        raise
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise GmlError(
            "INVALID_FEATURE_VALUES",
            "请核对特征列的类型，数值列不能包含无法转换的文本或无穷值。",
            port=port,
        ) from exc

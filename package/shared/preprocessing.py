"""在拟合表上学习各步规则，转换新表时只使用已学到的参数。"""

from dataclasses import dataclass, field

import polars as pl

from ._error import prepare as checks
from ._error.node import importing_sklearn


def _fill_category(column, method):
    if method == "keep":
        return None
    observed = column.cast(pl.String).drop_nulls()
    if method == "most_frequent" and len(observed):
        return observed.mode().min()
    marker = "（缺失）"
    while marker in observed:
        marker += "*"
    return marker


def _categories(frame, fill):
    columns = []
    for key, value in fill.items():
        column = frame[key].cast(pl.String)
        columns.append(column if value is None else column.fill_null(value))
    return pl.DataFrame(columns).to_numpy()


def _levels(encoder):
    # 缺失值不占独热编码的一列。整列缺失时保留一个同名空列。
    return [
        [value for value in levels if value is not None] or [None]
        for levels in encoder.categories_
    ]


def _encode(frame, fill, encoder):
    import numpy as np

    encoded = encoder.transform(_categories(frame, fill))
    start = 0
    drop = []
    for (name, value), levels in zip(fill.items(), encoder.categories_, strict=True):
        end = start + len(levels)
        if value is None:
            if frame[name].null_count():
                encoded[frame[name].is_null().to_numpy(), start:end] = np.nan
            if len(levels) > 1:
                drop.extend(
                    start + i for i, level in enumerate(levels) if level is None
                )
        start = end
    return np.delete(encoded, drop, axis=1) if drop else encoded


def _feature_names(numbers, categories, levels, target):
    names = numbers.copy()
    used = set(numbers)
    used.update(target if isinstance(target, list) else [target])
    for key, values in zip(categories, levels, strict=True):
        for value in values:
            base = name = key if value is None else f"{key}={value}"
            suffix = 1
            while name in used:
                suffix += 1
                name = f"{base} ({suffix})"
            names.append(name)
            used.add(name)
    return names


@dataclass
class _Step:
    settings: dict
    numbers: list[str]
    fill: dict
    scaler: object
    encoder: object
    columns: list[str]

    @property
    def inputs(self):
        return [*self.numbers, *self.fill]

    def transform(self, frame, port):
        checks.check_frame(frame, self.inputs, port)
        checks.check_size(len(self.columns), frame.height)
        if not frame.height:
            return pl.DataFrame(schema=dict.fromkeys(self.columns, pl.Float64))
        with checks.transforming(port):
            import numpy as np

            blocks = []
            if self.numbers:
                values = frame[self.numbers].cast(pl.Float64).to_numpy()
                blocks.append(self.scaler.transform(values))
            if self.fill:
                blocks.append(_encode(frame, self.fill, self.encoder))
            return pl.DataFrame(
                np.column_stack(blocks),
                schema=self.columns,
                orient="row",
                nan_to_null=True,
            )


@dataclass
class _TextStep:
    """只选原始文本，词表由模型在拟合时学习。"""

    text_column: str

    @property
    def settings(self):
        return {"text_column": self.text_column}

    @property
    def columns(self):
        return [self.text_column]

    @property
    def inputs(self):
        return self.columns

    def transform(self, frame, port):
        checks.check_text(frame, self.text_column, port)
        return frame[self.columns]


@dataclass
class _ImageStep:
    """将不同尺寸的图片统一成 RGB 像素特征，不读取文件名或类别。"""

    image_column: str
    side: int = 16

    @property
    def settings(self):
        return {"image_column": self.image_column}

    @property
    def inputs(self):
        return [self.image_column]

    @property
    def columns(self):
        return [f"像素_{i}" for i in range(self.side * self.side * 3)]

    def transform(self, frame, port):
        return pl.DataFrame(self.pixels(frame, port), schema=self.columns, orient="row")

    def pixels(self, frame, port):
        with importing_sklearn():
            import numpy as np
            from PIL import Image, ImageOps

        checks.check_images(frame, self.image_column, port)
        width = self.side * self.side * 3
        checks.check_size(width, frame.height, port=port)
        pixels = np.empty((frame.height, width), dtype=np.float32)
        size = (self.side, self.side)
        for i, value in enumerate(frame[self.image_column]):
            with checks.open_image(value, self.image_column, i + 1, port) as image:
                rgba = ImageOps.exif_transpose(image).convert("RGBA").resize(size)
                rgb = Image.new("RGB", size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                pixels[i] = np.asarray(rgb).ravel()
        pixels /= 255
        return pixels


@dataclass
class _ImageTextStep:
    """每行保留一个像素向量和一段文本，避免把每个像素转成 Python 对象。"""

    image_column: str
    text_column: str

    @property
    def settings(self):
        return {"image_column": self.image_column, "text_column": self.text_column}

    @property
    def inputs(self):
        return [self.image_column, self.text_column]

    @property
    def columns(self):
        return self.inputs

    def transform(self, frame, port):
        checks.check_text(frame, self.text_column, port)
        pixels = _ImageStep(self.image_column).pixels(frame, port)
        return pl.DataFrame(
            [pl.Series(self.image_column, pixels), frame[self.text_column]]
        )


@dataclass
class _ExtractionStep:
    """独立输出数值表。第二张表和预测新数据时只用已学到的词表。"""

    settings: dict
    image: _ImageStep | None
    vectorizer: object
    columns: list[str]

    @property
    def inputs(self):
        return list(self.settings.values())

    def transform(self, frame, port):
        if self.vectorizer is not None:
            text = self.settings["text_column"]
            checks.check_text(frame, text, port)
            checks.check_size(len(self.columns), frame.height, port=port)

        pixels = self.image.transform(frame, port) if self.image else None
        width = pixels.width if pixels is not None else 0
        if pixels is not None:
            pixels.columns = self.columns[:width]
        if self.vectorizer is None:
            return pixels

        names = self.columns[width:]
        with checks.transforming(port):
            if frame.height:
                values = self.vectorizer.transform(frame[text]).toarray()
                features = pl.DataFrame(values, schema=names, orient="row")
            else:
                features = pl.DataFrame(schema=dict.fromkeys(names, pl.Float64))
        return pixels.hstack(features) if pixels is not None else features


def _fit(frame, names, target, settings):
    with importing_sklearn():
        from sklearn.preprocessing import OneHotEncoder

        from .scaling import numeric_pipeline

    checks.check_frame(frame, names, "data")
    checks.check_size(len(names), frame.height)
    numbers, categories = [], []
    for key in names:
        group = numbers if frame[key].dtype.is_numeric() else categories
        group.append(key)
    checks.check_formula_columns(settings["formula"], numbers)
    rules = checks.column_rules(settings["column_rules"], numbers, categories)
    settings["column_rules"] = rules
    scaler = encoder = None
    with checks.transforming("data"):
        if numbers:
            values = frame[numbers].cast(pl.Float64)
            scaler = numeric_pipeline(values, settings).fit(values.to_numpy())
        fill = {
            key: _fill_category(
                frame[key], rules.get(key, {}).get("fill", settings["categorical"])
            )
            for key in categories
        }
        if fill:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                _categories(frame, fill)
            )
        levels = _levels(encoder) if encoder else []
        checks.check_size(len(numbers) + sum(map(len, levels)), frame.height)
        columns = _feature_names(numbers, categories, levels, target)
    return _Step(settings, numbers, fill, scaler, encoder, columns)


_ProcessingStep = _Step | _TextStep | _ImageStep | _ImageTextStep | _ExtractionStep


@dataclass(eq=False, frozen=True)
class Preprocessor:
    """可独立转换新数据的规则，不引用原表、切片或特征矩阵。"""

    target: str | list[str]
    steps: tuple[_ProcessingStep, ...] = field(repr=False)
    train_rows: int
    task: str

    @property
    def columns(self):
        return self.steps[-1].columns.copy()

    @property
    def original_columns(self):
        return Prepared.column_origins(self.steps[0])

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        for step in self.steps:
            frame = step.transform(frame, "other")
        return frame


@dataclass(eq=False)
class Prepared:
    data: pl.DataFrame
    other: pl.DataFrame | None
    train: pl.DataFrame
    valid: pl.DataFrame | None
    target: str | list[str]
    steps: tuple[_ProcessingStep, ...] = field(repr=False)

    @property
    def prepared(self):
        return self

    @property
    def input_fills(self):
        """串联时原始表对应第一步。直接读取拟合时保存的填充值，避免用预览页重新计算。"""
        first = self.steps[0] if self.steps else None
        if not isinstance(first, _Step):
            return None
        from math import isnan

        values = first.scaler.steps[0][1].statistics_.tolist() if first.numbers else []
        values = [None if isnan(value) else value for value in values]
        return {**dict(zip(first.numbers, values, strict=True)), **first.fill}

    @property
    def original_columns(self):
        return self.column_origins(self.steps[0])

    @staticmethod
    def column_origins(first):
        """按编码器的输出顺序追溯来源，列名中含等号时也能对应。"""
        if not isinstance(first, _Step):
            return {}
        names = list(first.numbers)
        if first.encoder is not None:
            for name, levels in zip(first.fill, _levels(first.encoder), strict=True):
                names.extend([name] * len(levels))
        return dict(zip(first.columns, names, strict=True))

    @property
    def rules(self) -> Preprocessor:
        return Preprocessor(
            self.target,
            self.steps,
            self.train.height,
            getattr(self.data, "task", "auto"),
        )

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        return self.rules.transform(frame)

    def refit(self, data, other=None) -> "Prepared":
        """在新一折的原始行上重新学习所有步骤。"""
        current = data
        for step in self.steps:
            if isinstance(step, _Step):
                current = prepare(current, target=self.target, **step.settings)
            elif isinstance(step, _ExtractionStep):
                current = extract_features(current, target=self.target, **step.settings)
            else:
                current = _prepare_columns(current, None, self.target, step)
        current.other = other
        if other is not None:
            current.valid = current.transform(other)
        return current


def prepare_text(data, other=None, *, target, text_column) -> Prepared:
    return _prepare_columns(data, other, target, _TextStep(text_column))


def prepare_images(data, other=None, *, target, image_column) -> Prepared:
    return _prepare_columns(data, other, target, _ImageStep(image_column))


def prepare_image_text(
    data, other=None, *, target, image_column, text_column
) -> Prepared:
    return _prepare_columns(
        data, other, target, _ImageTextStep(image_column, text_column)
    )


def extract_features(
    data, other=None, *, target="", image_column="", text_column=""
) -> Prepared:
    """把所选列转换为普通表格模型可直接使用的数值特征。"""
    settings = {}
    if image_column != "":
        settings["image_column"] = image_column
    if text_column != "":
        settings["text_column"] = text_column
    target = checks.input_target(data, target, settings)
    image = _ImageStep(image_column) if image_column else None
    columns = image.columns if image else []
    vectorizer = None
    if text_column:
        from .ml.providers.sklearn import text_vectorizer

        checks.check_text(data, text_column, "data")
        # 独立特征表会展开为稠密列，限制词表大小。逐折拟合时只读取当前折的训练行。
        with importing_sklearn():
            vectorizer = text_vectorizer(max_features=512)
        with checks.transforming("data"):
            vectorizer.fit(data[text_column])
        columns.extend(f"文本_{word}" for word in vectorizer.get_feature_names_out())
    # 避免后续「处理特征」把与目标同名的数值特征误删。
    targets = set(target) if isinstance(target, list) else {target}
    for i, name in enumerate(columns):
        while name in targets:
            name += "（特征）"
        columns[i] = name
    step = _ExtractionStep(settings, image, vectorizer, columns)
    return _apply_columns(data, other, target, step)


def _prepare_columns(data, other, target, step):
    target = checks.input_target(data, target, step.settings)
    return _apply_columns(data, other, target, step)


def _apply_columns(data, other, target, step):
    return Prepared(
        data,
        other,
        step.transform(data, "data"),
        step.transform(other, "other") if other is not None else None,
        target,
        (step,),
    )


def prepare(
    data,
    other=None,
    *,
    target="",
    exclude="",
    numeric="median",
    categorical="most_frequent",
    standardize=True,
    minmax=False,
    formula=None,
    column_rules=None,
) -> Prepared:
    """只用第一张表拟合。再次接入处理后的特征时，在原有步骤后追加一步。"""
    checks.check_options(numeric, categorical, standardize, minmax)
    previous = data if isinstance(data, Prepared) else None
    raw = previous.data if previous else data
    target, names = checks.feature_names(raw, target, exclude, previous)
    frame = previous.train if previous else raw
    settings = dict(
        exclude=exclude,
        numeric=numeric,
        categorical=categorical,
        standardize=standardize,
        minmax=minmax,
        formula=formula,
        column_rules=column_rules,
    )
    step = _fit(frame, names, target, settings)
    steps = previous.steps + (step,) if previous else (step,)
    valid = other
    if previous:
        if other is None:
            other, valid = previous.other, previous.valid
        else:
            valid = previous.transform(other)
    return Prepared(
        raw,
        other,
        step.transform(frame, "data"),
        step.transform(valid, "other") if valid is not None else None,
        target,
        steps,
    )

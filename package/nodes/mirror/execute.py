"""从当前工作区读取指定版本，缺失时不回退到训练步骤。"""

import polars as pl

from package.shared._error import mirror as checks
from package.shared.training import Fitted


def read_object(kind, *, object_id="", reader=None):
    checks.check_id(object_id)
    value = reader(kind, object_id) if reader is not None else None
    if not isinstance(value, pl.DataFrame if kind == "data" else Fitted):
        checks.unavailable(object_id)
    return value

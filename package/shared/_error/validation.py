"""给折外预测中的错误补上参数位置或具体折号。"""

from contextlib import contextmanager

from .base import GmlError


@contextmanager
def building_plan():
    try:
        yield
    except GmlError as exc:
        if exc.field != "folds":
            raise
        raise GmlError(
            exc.code,
            f"无法生成单表预测。{exc.message}也可以接入单独的验证表。",
            field="oof_folds",
            details=exc.details,
        ) from exc


@contextmanager
def checking_fold(number):
    try:
        yield
    except GmlError as exc:
        raise GmlError(
            exc.code,
            f"第 {number} 折无法完成验证。{exc.message}",
            field=exc.field,
            port=exc.port,
            details={**exc.details, "fold": number},
        ) from exc

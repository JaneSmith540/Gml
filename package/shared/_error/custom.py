"""指出出错的拼图文件或执行入口。"""

from contextlib import contextmanager

from .base import GmlError


def require(condition, message):
    if not condition:
        raise GmlError("CUSTOM_DEFINITION", message)


@contextmanager
def reading(name):
    try:
        yield
    except (
        SyntaxError,
        OSError,
        UnicodeError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        detail = (
            exc.message
            if isinstance(exc, GmlError)
            else "请检查文件编码、Python 语法和 PIECE 声明。"
        )
        if isinstance(exc, SyntaxError) and exc.lineno:
            detail = f"请检查第 {exc.lineno} 行的 Python 语法。"
        raise GmlError("CUSTOM_DEFINITION", f"无法加载「{name}」。{detail}") from exc


@contextmanager
def executing(kind):
    try:
        yield
    except GmlError:
        raise
    except ModuleNotFoundError as exc:
        raise GmlError(
            "CUSTOM_DEPENDENCY",
            f"「{kind}」缺少模块「{exc.name}」。请在运行环境中安装所需依赖。",
        ) from exc
    except Exception as exc:
        raise GmlError(
            "CUSTOM_EXECUTION",
            f"「{kind}」执行失败（{type(exc).__name__}）。请检查 execute 的参数和实现。",
        ) from exc


def check_outputs(kind, value, names):
    if not isinstance(value, dict) or value.keys() != names.keys():
        raise GmlError(
            "CUSTOM_OUTPUTS",
            f"「{kind}」需要返回包含以下出口的字典：{'、'.join(names)}。",
        )

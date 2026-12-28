"""检查拼图声明的模型能力名。"""

from .base import GmlError


def check_model_fields(role, state, provider):
    for key, value, label in (
        ("role", role, "模型角色"),
        ("provider", provider, "模型库"),
    ):
        if value is not None and (
            not isinstance(value, str)
            or not value.isidentifier()
            or value.startswith("_")
        ):
            raise GmlError(
                "INVALID_MODEL_FIELD",
                f"请用有效的标识符填写{label}，例如 estimator 或 sklearn。",
                field=key,
            )
    if state not in (None, "definition", "ready"):
        raise GmlError(
            "INVALID_MODEL_STATE",
            "模型状态应为 definition（定义）或 ready（已就绪）。",
            field="state",
        )


def check_capabilities(names):
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise GmlError(
                "INVALID_CAPABILITY",
                "请用公开的方法名声明模型能力，例如 predict 或 transform。",
                field="capabilities",
            )

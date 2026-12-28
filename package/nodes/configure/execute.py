"""为同一份模型定义生成独立配置。"""

from package.shared._error.model_options import check_definition
from package.shared.model_options import ConfiguredModel


def configure_model(
    definition, *, max_depth=6, seed=42, kwargs=None
) -> ConfiguredModel:
    check_definition(definition, allow_configured=False)
    return definition.configure(max_depth=max_depth, seed=seed, kwargs=kwargs)

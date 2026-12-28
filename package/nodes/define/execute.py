"""将算法和参数一起传给训练拼图，训练时再创建模型实例。"""

from package.shared._error.model_options import check_model_options
from package.shared.model_options import ModelDefinition


def define_model(
    *, algorithm="linear", max_depth=6, seed=42, kwargs=None
) -> ModelDefinition:
    options = {} if kwargs is None else kwargs
    check_model_options(algorithm, max_depth, seed, options)
    return ModelDefinition(algorithm, max_depth, seed, options)

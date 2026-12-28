"""只记录所选算法，训练时再创建模型。"""

from package.shared._error.model_options import check_algorithm
from package.shared.model_options import ModelDefinition


def define_model(*, algorithm="linear") -> ModelDefinition:
    check_algorithm(algorithm)
    return ModelDefinition(algorithm)

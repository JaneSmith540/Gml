"""兼容从此处导入的 sklearn 模型声明与发现函数。"""

from .ml.providers.sklearn import estimators
from .ml.specs import ModelSpec as Estimator

__all__ = ["Estimator", "estimators"]

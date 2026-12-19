"""保留已有的 Python 分折入口，划分和逐折验证复用公共实现。"""

from package.shared.folds import FoldPlan, make_folds

__all__ = ["FoldPlan", "make_folds"]

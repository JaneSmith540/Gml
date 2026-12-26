"""核对 sklearn 的模型发现、任务能力和搜索信息。"""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

from package.shared.estimators import Estimator, estimators as legacy_estimators

from .sklearn import estimators


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class SklearnProviderTests(unittest.TestCase):
    def test_catalog_preserves_model_names_and_single_target_tasks(self):
        models = estimators()
        self.assertIs(legacy_estimators(), models)
        forest = models["RandomForestClassifier"]
        self.assertIsInstance(forest, Estimator)
        self.assertEqual(forest.provider, "sklearn")
        self.assertEqual(forest.modalities, ("tabular",))
        self.assertEqual(forest.tasks, ("binary", "multiclass"))
        self.assertEqual(forest.group, "集成学习")
        self.assertEqual(forest.label, "随机森林分类")
        self.assertIn("rf", forest.aliases)
        self.assertEqual(models["RidgeCV"].label, "岭回归（交叉验证）")
        self.assertEqual(models["QuantileRegressor"].tasks, ("regression",))

    def test_binary_only_classifier_respects_sklearn_tags(self):
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.utils import get_tags

        tags = get_tags(DecisionTreeClassifier())
        tags.classifier_tags.multi_class = False
        with (
            patch("sklearn.utils.get_tags", return_value=tags),
            patch(
                "sklearn.utils.discovery.all_estimators",
                return_value=[("DecisionTreeClassifier", DecisionTreeClassifier)],
            ),
        ):
            # 使用独立扫描，不改动其他测试读取的缓存。
            models = estimators.__wrapped__()
        self.assertEqual(models["DecisionTreeClassifier"].tasks, ("binary",))

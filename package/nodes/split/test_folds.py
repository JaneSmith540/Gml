"""折号可复现，时间滚动窗口始终只用过去的行。"""

import unittest
from importlib.util import find_spec

if find_spec("sklearn") is None:
    raise unittest.SkipTest("未安装 sklearn 可选依赖，跳过分折测试")

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from package.shared._error import GmlError
from .folds import make_folds


class FoldTests(unittest.TestCase):
    def test_kfold_matches_sklearn_and_covers_each_row_once(self):
        plan = make_folds(11, method="kfold", folds=3, seed=42)
        other = make_folds(11, method="kfold", folds=3, seed=42)
        np.testing.assert_array_equal(plan.membership, other.membership)
        expected = KFold(3, shuffle=True, random_state=42).split(range(11))
        seen = []
        for number, (left, right) in enumerate(expected, start=1):
            first, second = plan.indices(number)
            np.testing.assert_array_equal(first, left)
            np.testing.assert_array_equal(second, right)
            self.assertFalse(set(first) & set(second))
            seen.extend(second)
        self.assertEqual(sorted(seen), list(range(11)))

    def test_stratification_preserves_category_ratios(self):
        labels = np.array(["甲"] * 3 + ["乙"] * 6)
        plan = make_folds(9, method="kfold", folds=3, seed=7, stratify=labels)
        expected = StratifiedKFold(3, shuffle=True, random_state=7).split(
            range(9), labels
        )
        for number, (_, valid) in enumerate(expected, start=1):
            _, second = plan.indices(number)
            np.testing.assert_array_equal(second, valid)
            self.assertCountEqual(labels[second].tolist(), ["甲", "乙", "乙"])

    def test_time_windows_keep_the_remainder_in_the_initial_window(self):
        plan = make_folds(
            11, method="time_rolling_window", folds=3, seed=7, stratify=np.arange(11)
        )
        self.assertEqual(plan.membership.tolist(), [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3])
        for number, start in enumerate((0, 2, 4), start=1):
            first, second = plan.indices(number)
            self.assertEqual(first.tolist(), list(range(start, start + 5)))
            self.assertEqual(second.tolist(), [start + 5, start + 6])
            self.assertLess(max(first), min(second))

    def test_invalid_parameters_identify_the_field(self):
        defaults = dict(n_rows=4, method="kfold", folds=2, seed=42)
        for changes, field in (
            ({"method": "other"}, "method"),
            ({"folds": True}, "folds"),
            ({"folds": 5}, "folds"),
            ({"folds": 1001, "n_rows": 1002}, "folds"),
            ({"folds": 4, "method": "time_rolling_window"}, "folds"),
            ({"seed": -1}, "seed"),
            ({"stratify": [0, 1]}, "target"),
            ({"stratify": [0, 1, 0, np.nan]}, "target"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(GmlError) as caught:
                    make_folds(**(defaults | changes))
                self.assertEqual(caught.exception.field, field)
        with self.assertRaisesRegex(GmlError, "减少折数.*不分层") as caught:
            make_folds(**defaults, stratify=[0, 0, 0, 1])
        self.assertEqual(caught.exception.details["smallestClass"], 1)
        plan = make_folds(**defaults)
        for number in (False, 0, 3):
            with self.assertRaises(GmlError) as caught:
                plan.indices(number)
            self.assertEqual(caught.exception.field, "fold")

"""验证截取行数、顺序和列类型。"""

import unittest

import polars as pl
from polars.testing import assert_frame_equal

from .definition import SPEC
from .execute import first_rows


class FirstRowsTests(unittest.TestCase):
    def test_order_schema_and_source(self):
        data = pl.DataFrame({"编号": ["007", "001", None], "值": [3, None, 1]})
        original = data.clone()
        assert_frame_equal(first_rows(data, count=2), original[:2])
        assert_frame_equal(data, original)

    def test_default_long_request_and_empty_input(self):
        data = pl.DataFrame({"值": range(15)})
        self.assertEqual(SPEC["params"]["count"]["default"], 10)
        assert_frame_equal(first_rows(data), data[:10])
        assert_frame_equal(first_rows(data, count=10**30), data)
        assert_frame_equal(first_rows(data.clear()), data.clear())

    def test_count_must_be_a_positive_integer(self):
        for count in (0, -1, True, False, 1.0, "2", None):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "正整数"),
            ):
                first_rows(pl.DataFrame(), count=count)

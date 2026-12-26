import unittest

from eval_matrix import compare


class ResultChecks(unittest.TestCase):
    def setUp(self):
        self.rows = {"a": {"prompt": "p", "expected_contains": "ok"}}
        self.ref = {
            "model": "m",
            "results": [{"id": "a", "prompt": "p", "output": "ok"}],
        }

    def check(self, **update):
        out = {**self.ref, "results": [{**self.ref["results"][0], **update}]}
        return compare("m", self.rows, self.ref, out)

    def test_equal(self):
        self.assertEqual(self.check(), [])

    def test_same_substring_different_answer(self):
        self.assertEqual(
            self.check(output="ok!"), [("a", "comparison", "different generated text")]
        )

    def test_invalid(self):
        for update in (
            {"output": " "},
            {"error": "timeout"},
            {"prompt": "q"},
            {"output": "no"},
        ):
            self.assertTrue(self.check(**update))

    def test_missing_duplicate_or_mismatched(self):
        for data in (
            {"results": []},
            {"results": self.ref["results"] * 2},
            {"model": "other"},
        ):
            with self.assertRaises(ValueError):
                compare("m", self.rows, self.ref, {**self.ref, **data})

    def test_media_path(self):
        self.rows["a"]["path"] = "a.png"
        self.assertTrue(self.check(path="b.png"))

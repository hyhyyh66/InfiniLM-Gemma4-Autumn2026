"""Input checks without importing a device runtime."""

import math
import unittest
from unittest.mock import Mock

from c550_reference import encode, validate_inputs


def tensor(*shape):
    obj = Mock(shape=shape, ndim=len(shape))
    obj.numel.return_value = math.prod(shape)
    return obj


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.batch = {"input_ids": tensor(1, 5), "attention_mask": tensor(1, 5)}

    def test_text(self):
        proc = Mock(return_value=self.batch)
        proc.apply_chat_template.return_value = "rendered"
        batch = encode(proc, "text", {"prompt": "hello"}, None)
        validate_inputs(batch, "text")
        proc.assert_called_once_with(
            text="rendered", add_special_tokens=False, return_tensors="pt"
        )
        self.assertFalse(proc.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_mismatched_mask(self):
        for shape in [(1, 4), (2, 5), (5,), (0,)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                validate_inputs(
                    {**self.batch, "attention_mask": tensor(*shape)}, "text"
                )

    def test_media_requires_real_content(self):
        for kind, keys in [
            ("image", ("pixel_values", "image_position_ids")),
            ("audio", ("input_features", "input_features_mask")),
        ]:
            batch = {**self.batch, **{k: tensor(1, 2, 3) for k in keys}}
            validate_inputs(batch, kind)
            for key in keys:
                with self.assertRaisesRegex(ValueError, key):
                    validate_inputs({**batch, key: tensor(0)}, kind)
                with self.assertRaisesRegex(ValueError, key):
                    validate_inputs({k: v for k, v in batch.items() if k != key}, kind)

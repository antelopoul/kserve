# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare kserve.utils.json_utils with the standard library on generated input.

The inputs are seeded, so a failure reproduces. Sizes and nesting depths sweep
the points where a serializer's output buffer has to grow.
"""

import json
import math
import random
import struct

import numpy as np
import pytest

from kserve.utils.json_utils import dumps, loads

SEED = 20261218


def stdlib_dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()


def random_float(rnd: random.Random) -> float:
    kind = rnd.random()
    if kind < 0.45:
        while True:
            value = struct.unpack("<d", rnd.getrandbits(64).to_bytes(8, "little"))[0]
            if math.isfinite(value):
                return value
    if kind < 0.7:
        return round(rnd.uniform(-1e3, 1e3), rnd.randint(0, 17))
    if kind < 0.85:
        return rnd.choice(
            [0.0, -0.0, 1.0, 0.1, 1e16, 1e-5, 1e-7, 5e-324, 1.7976931348623157e308]
        )
    return float(np.float32(rnd.uniform(-1, 1)))


def random_int(rnd: random.Random) -> int:
    return rnd.choice(
        [
            0,
            -1,
            2**31,
            -(2**31),
            2**53 + 1,
            2**63 - 1,
            -(2**63),
            2**64 - 1,
            rnd.randint(-(10**6), 10**6),
            rnd.getrandbits(rnd.randint(1, 63)) * rnd.choice([1, -1]),
        ]
    )


SPECIAL_STRINGS = [
    "",
    '"',
    "\\",
    "/",
    "\n",
    "\r",
    "\t",
    "\b",
    "\f",
    "\x00",
    "\x1f",
    "\x7f",
    " ",
    " ",
    "é",
    "€",
    "😀",
    "\U0010ffff",
    "﻿",
    "</script>",
    '{"a":1}',
]


def random_string(rnd: random.Random) -> str:
    parts = []
    for _ in range(rnd.randint(0, 12)):
        kind = rnd.random()
        if kind < 0.35:
            parts.append(rnd.choice(SPECIAL_STRINGS))
        elif kind < 0.7:
            parts.append(chr(rnd.randint(32, 126)))
        else:
            code = rnd.randint(0, 0x10FFFF)
            while 0xD800 <= code <= 0xDFFF:
                code = rnd.randint(0, 0x10FFFF)
            parts.append(chr(code))
    return "".join(parts)


def random_value(rnd: random.Random, depth: int = 0):
    kind = rnd.random()
    if depth < 6 and kind < 0.22:
        return [random_value(rnd, depth + 1) for _ in range(rnd.randint(0, 5))]
    if depth < 6 and kind < 0.44:
        return {
            random_string(rnd): random_value(rnd, depth + 1)
            for _ in range(rnd.randint(0, 5))
        }
    if kind < 0.58:
        return random_float(rnd)
    if kind < 0.72:
        return random_int(rnd)
    if kind < 0.86:
        return random_string(rnd)
    return rnd.choice([None, True, False])


def nested(shape: str, levels: int):
    value = []
    for i in range(levels):
        if shape == "list":
            value = [value]
        elif shape == "dict":
            value = {"k": value}
        elif shape == "list_of_dict":
            value = [{"level": i, "kkkk": value}]
        else:
            value = [value, 1, "é", None, 2.5]
    return value


class TestRandomDocuments:
    def test_round_trips_exactly_through_stdlib_and_loads(self):
        rnd = random.Random(SEED)
        for _ in range(20_000):
            value = random_value(rnd)
            out = dumps(value)
            assert json.loads(out) == value, value
            assert loads(out) == value, value

    def test_output_is_json_for_any_float(self):
        rnd = random.Random(SEED + 1)
        for _ in range(50_000):
            value = random_float(rnd)
            out = dumps(value)
            assert float(json.loads(out)) == value
            assert math.copysign(1.0, float(json.loads(out))) == math.copysign(
                1.0, value
            )

    def test_integers_are_written_in_full(self):
        rnd = random.Random(SEED + 2)
        for _ in range(20_000):
            value = random_int(rnd)
            assert dumps(value) == str(value).encode()

    def test_strings_match_stdlib_bytes(self):
        rnd = random.Random(SEED + 3)
        for _ in range(20_000):
            value = {random_string(rnd): random_string(rnd)}
            assert dumps(value) == stdlib_dumps(value), value

    def test_key_order_is_preserved(self):
        rnd = random.Random(SEED + 4)
        keys = [random_string(rnd) + str(i) for i in range(500)]
        out = loads(dumps({key: 1 for key in keys}))
        assert list(out) == keys


class TestSizeBoundaries:
    @pytest.mark.parametrize("char", ["a", '"', "\n", "\x01", "é", "€", "😀"])
    def test_string_lengths(self, char):
        for length in list(range(0, 300)) + list(range(300, 4000, 7)):
            value = char * length
            assert dumps(value) == stdlib_dumps(value)
            assert dumps({value: value}) == stdlib_dumps({value: value})

    @pytest.mark.parametrize("kind", ["int", "short_float", "bool", "none", "str"])
    def test_flat_array_lengths(self, kind):
        rnd = random.Random(SEED + 5)
        make = {
            "int": lambda: rnd.randint(-(2**63), 2**63 - 1),
            "short_float": lambda: round(rnd.random(), 3),
            "bool": lambda: rnd.random() < 0.5,
            "none": lambda: None,
            "str": lambda: "é\n" * rnd.randint(0, 20),
        }[kind]
        for length in list(range(0, 400)) + list(range(400, 2500, 13)):
            value = [make() for _ in range(length)]
            assert dumps(value) == stdlib_dumps(value)

    def test_float_array_lengths(self):
        rnd = random.Random(SEED + 6)
        for length in list(range(0, 400)) + list(range(400, 2500, 13)):
            value = [
                rnd.uniform(-1, 1) * 1e308 * rnd.random() ** 20 for _ in range(length)
            ]
            assert json.loads(dumps(value)) == value

    def test_large_arrays(self):
        value = np.random.default_rng(1).uniform(-1, 1, 1_000_000).tolist()
        assert json.loads(dumps(value)) == value

    @pytest.mark.parametrize("shape", ["list", "dict", "list_of_dict", "wide"])
    def test_nesting_depths(self, shape):
        step = 2 if shape == "list_of_dict" else 1
        for levels in range(1, 100 // step):
            value = nested(shape, levels)
            assert dumps(value) == stdlib_dumps(value)

    def test_excessive_nesting_raises_value_error(self):
        with pytest.raises(ValueError):
            dumps(nested("list", 100_000))


class TestNumpy:
    @pytest.mark.parametrize(
        "dtype",
        [
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.float16,
            np.float32,
            np.float64,
            np.bool_,
        ],
    )
    def test_arrays_match_their_list_form(self, dtype):
        rnd = np.random.default_rng(3)
        sizes = list(range(0, 200)) + [511, 512, 513, 1024, 4096, 4097, 65_536]
        for size in sizes:
            array = (rnd.standard_normal(size) * 100).astype(dtype)
            expected = json.loads(dumps({"a": array.tolist()}))
            assert json.loads(dumps({"a": array})) == expected, size

    def test_multi_dimensional(self):
        array = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        assert json.loads(dumps(array)) == array.tolist()

    def test_numpy_scalars(self):
        value = {"i": np.int64(5), "f": np.float64(1.5), "b": np.bool_(True)}
        assert json.loads(dumps(value)) == {"i": 5, "f": 1.5, "b": True}


class TestNonFinite:
    def test_become_null_in_every_container(self):
        value = {
            "a": [math.nan, math.inf, -math.inf],
            "b": {"c": (math.nan,)},
            "d": np.array([np.nan, 1.0, np.inf]),
            "e": np.float32("nan"),
        }
        assert json.loads(dumps(value)) == {
            "a": [None, None, None],
            "b": {"c": [None]},
            "d": [None, 1.0, None],
            "e": None,
        }

    def test_finite_neighbours_are_untouched(self):
        assert json.loads(dumps([1.5, math.nan, 2.5])) == [1.5, None, 2.5]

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

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kserve.utils.json_utils import JSONResponse, dumps, loads


class TestLoads:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            (b'{"instances": [[1, 2.5], [3, 4]]}', {"instances": [[1, 2.5], [3, 4]]}),
            (b"[]", []),
            (b'"scalar"', "scalar"),
            (b"null", None),
            (b'{"u": "h\xc3\xa9llo \xf0\x9f\x98\x80"}', {"u": "héllo \U0001f600"}),
            (b'{"big": 12345678901234567890}', {"big": 12345678901234567890}),
            (b'{"a": 1, "a": 2}', {"a": 2}),
        ],
    )
    def test_valid(self, raw, expected):
        assert loads(raw) == expected

    def test_accepts_str_and_bytearray(self):
        assert loads('{"a": 1}') == {"a": 1}
        assert loads(bytearray(b'{"a": 1}')) == {"a": 1}

    def test_accepts_memoryview(self):
        assert loads(memoryview(b'{"a": 1}')) == {"a": 1}

    @pytest.mark.parametrize(
        "raw",
        [b"", b"{", b'{"a": }', b'{"a": 1} trailing', b"\xff\xfe", b"{'a': 1}"],
    )
    def test_invalid_raises_value_error(self, raw):
        with pytest.raises(ValueError):
            loads(raw)

    @pytest.mark.parametrize("raw", [b"NaN", b"Infinity", b"-Infinity", b'{"a": NaN}'])
    def test_rejects_nan_and_infinity_literals(self, raw):
        with pytest.raises(ValueError):
            loads(raw)

    def test_does_not_crash_on_deep_nesting(self):
        with pytest.raises(ValueError):
            loads(b"[" * 100_000 + b"]" * 100_000)

    @pytest.mark.parametrize("depth", [300, 10_000])
    def test_rejects_deeply_nested_arrays(self, depth):
        with pytest.raises(ValueError):
            loads(b"[" * depth + b"]" * depth)

    @pytest.mark.parametrize("depth", [300, 10_000])
    def test_rejects_deeply_nested_objects(self, depth):
        with pytest.raises(ValueError):
            loads(b'{"a":' * depth + b"1" + b"}" * depth)

    def test_accepts_moderate_nesting(self):
        assert loads(b"[" * 100 + b"]" * 100) is not None

    def test_distinct_documents_do_not_share_keys(self):
        for i in range(2000):
            doc = json.dumps({f"k{i}": i, "admin": bool(i % 2)}).encode()
            assert loads(doc) == {f"k{i}": i, "admin": bool(i % 2)}

    # Colliding key from the orjson key cache poisoning report:
    # https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/
    def test_colliding_key_does_not_overwrite_another_key(self):
        doc = b'{"admin": false, "group:tkim2bobgfja6gmln7n": true}'
        assert loads(doc) == {"admin": False, "group:tkim2bobgfja6gmln7n": True}

    def test_colliding_key_is_not_replaced_by_one_from_an_earlier_call(self):
        loads(b'{"admin": false}')
        doc = b'{"group:tkim2bobgfja6gmln7n": true}'
        assert loads(doc) == {"group:tkim2bobgfja6gmln7n": True}


class TestDumps:
    @pytest.mark.parametrize(
        "obj",
        [
            {"predictions": [1, 2, 3]},
            {"a": {"b": [1.5, None, True, "x"]}},
            {"u": "héllo \U0001f600"},
            {"big": 2**63 - 1},
            [],
            "str",
        ],
    )
    def test_returns_compact_bytes(self, obj):
        out = dumps(obj)
        assert isinstance(out, bytes)
        assert out == json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()

    def test_nan_and_infinity_become_null(self):
        assert dumps({"a": math.nan, "b": math.inf, "c": -math.inf}) == (
            b'{"a":null,"b":null,"c":null}'
        )

    def test_numpy_values(self):
        obj = {
            "arr": np.array([[1.5, 2.5], [3.5, 4.5]]),
            "f32": np.float32(1.5),
            "i64": np.int64(3),
            "b": np.bool_(True),
        }
        assert json.loads(dumps(obj)) == {
            "arr": [[1.5, 2.5], [3.5, 4.5]],
            "f32": 1.5,
            "i64": 3,
            "b": True,
        }

    @pytest.mark.parametrize(
        "dtype", [np.int8, np.int32, np.int64, np.uint8, np.float32, np.float64]
    )
    def test_numpy_dtypes(self, dtype):
        arr = np.arange(6).reshape(2, 3).astype(dtype)
        assert json.loads(dumps({"a": arr})) == {"a": arr.tolist()}

    @pytest.mark.parametrize("depth", [300, 10_000])
    def test_rejects_deeply_nested_lists(self, depth):
        obj = []
        for _ in range(depth):
            obj = [obj]
        with pytest.raises(ValueError):
            dumps(obj)

    @pytest.mark.parametrize("depth", [300, 10_000])
    def test_rejects_deeply_nested_dicts(self, depth):
        obj = {}
        for _ in range(depth):
            obj = {"k": obj}
        with pytest.raises(ValueError):
            dumps(obj)

    @pytest.mark.parametrize("depth", [1, 10, 90])
    def test_serializes_moderate_nesting(self, depth):
        obj = []
        for _ in range(depth):
            obj = [{"level": 1, "k": obj}]
        assert loads(dumps(obj)) == obj

    @pytest.mark.parametrize("n", [1, 2, 7, 64, 1000, 4097, 65_537, 300_000])
    def test_float64_array_worst_case_width(self, n):
        # Each element needs 23-24 bytes of JSON text; the orjson NumPy writer
        # reserved 8 (CVE-2026-120506).
        arr = np.full(n, -1.2345678901234567e-300, dtype=np.float64)
        out = dumps({"a": arr})
        assert loads(out) == {"a": arr.tolist()}

    @pytest.mark.parametrize("n", [1, 100, 10_000])
    def test_float64_array_random_values_roundtrip(self, n):
        arr = np.random.default_rng(n).standard_normal(n) * 10.0 ** np.random.default_rng(
            n + 1
        ).integers(-300, 300, n)
        assert loads(dumps({"a": arr}))["a"] == arr.tolist()

    def test_float64_array_nan_and_inf_become_null(self):
        arr = np.array([1.5, np.nan, np.inf, -np.inf], dtype=np.float64)
        assert loads(dumps({"a": arr})) == {"a": [1.5, None, None, None]}

    def test_rejects_deep_nesting_around_ndarray(self):
        obj = [np.zeros(3)]
        for _ in range(300):
            obj = [obj]
        with pytest.raises(ValueError):
            dumps(obj)

    def test_non_string_keys(self):
        assert json.loads(dumps({1: "a", 2: "b"})) == {"1": "a", "2": "b"}

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError):
            dumps({"x": object()})

    def test_roundtrip_large_payload(self):
        data = {"data": np.random.default_rng(0).random(50_000).tolist()}
        assert loads(dumps(data)) == data


class TestJSONResponse:
    def test_renders_numpy_and_sets_content_type(self):
        app = FastAPI(default_response_class=JSONResponse)

        @app.get("/np")
        def np_route():
            return JSONResponse({"p": np.array([1.5, 2.5]), "n": np.int64(7)})

        resp = TestClient(app).get("/np")
        assert resp.status_code == 200
        assert resp.json() == {"p": [1.5, 2.5], "n": 7}
        assert resp.headers["content-type"].startswith("application/json")

    def test_status_code_and_headers(self):
        app = FastAPI()

        @app.get("/err")
        def err_route():
            return JSONResponse(
                {"error": "bad"}, status_code=400, headers={"x-test": "1"}
            )

        resp = TestClient(app).get("/err")
        assert resp.status_code == 400
        assert resp.headers["x-test"] == "1"
        assert resp.json() == {"error": "bad"}


class TestNoOrjson:
    def test_kserve_package_does_not_import_orjson(self):
        root = Path(__file__).resolve().parents[1] / "kserve"
        offenders = []
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(n == "orjson" or n.startswith("orjson.") for n in names):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")
        assert not offenders, f"orjson imported in: {offenders}"

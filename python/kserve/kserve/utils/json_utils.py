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

import math
from typing import Any, Union

import jiter
import numpy as np
from fastapi.responses import JSONResponse as _FastAPIJSONResponse


def _default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _nulls_for_non_finite(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    elif isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _nulls_for_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nulls_for_non_finite(v) for v in obj]
    return obj


def loads(data: Union[bytes, bytearray, memoryview, str]) -> Any:
    """Parse JSON, raising ValueError on malformed input or NaN/Infinity literals."""
    if isinstance(data, str):
        data = data.encode()
    elif not isinstance(data, bytes):
        data = bytes(data)
    return jiter.from_json(data, allow_inf_nan=False)


def dumps(obj: Any) -> bytes:
    """Serialize to compact UTF-8 JSON bytes. NaN and Infinity become null."""
    try:
        try:
            return jiter.to_json(obj, fallback=_default, allow_inf_nan=False)
        except ValueError:
            # Rare path: jiter has no mode that writes non-finite floats as null.
            return jiter.to_json(
                _nulls_for_non_finite(obj), fallback=_default, allow_inf_nan=False
            )
    except (TypeError, RecursionError) as e:
        raise ValueError(str(e)) from e


class JSONResponse(_FastAPIJSONResponse):
    """JSON response that serializes numpy values and non-string keys."""

    def render(self, content: Any) -> bytes:
        return dumps(content)

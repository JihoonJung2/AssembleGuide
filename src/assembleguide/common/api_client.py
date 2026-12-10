"""서버(FastAPI) 호출 — 표준 라이브러리만 사용."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(base: str, path: str, body: dict | None = None, timeout: float = 10) -> dict:
    """GET(body 없음) 또는 POST(JSON) → 응답 JSON. 실패하면 RuntimeError."""
    data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    req = Request(
        base + path, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as e:
        raise RuntimeError(
            f'{path}: HTTP {e.code}: {e.read().decode("utf-8", errors="replace")}'
        ) from e
    except (URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"{path}: {e}") from e

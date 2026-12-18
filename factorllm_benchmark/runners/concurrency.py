"""Run model calls in parallel while results are handled on the calling thread.

Runners pass the questions still to answer and a function that makes one model
call. The calls run in a thread pool; each result comes back to the runner's
own thread, which scores it, writes the result table and saves, so that code
needs no locking.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def effective_concurrency(client: Any, requested: int) -> int:
    """Concurrency a client can take: in-process local models run one call at a time."""
    requested = max(1, int(requested))
    if requested > 1 and not getattr(client, "supports_concurrency", True):
        logger.warning(
            "%s 是进程内加载的本地模型，不支持并发，按 concurrency=1 运行；"
            "并发请改用 vLLM（见 docs/vllm.md）",
            getattr(client, "name", client),
        )
        return 1
    return requested


def map_calls(
    items: Iterable[T],
    call: Callable[[T], R],
    concurrency: int = 1,
    delay: float = 0.0,
) -> Iterator[tuple[T, R | None, Exception | None]]:
    """Yield ``(item, result, error)`` for each item as its call finishes.

    With ``concurrency <= 1`` the calls run in order on this thread, sleeping
    ``delay`` seconds between them, exactly as a plain loop would. Otherwise up
    to ``concurrency`` calls are in flight at once and results arrive in
    completion order; ``delay`` then spaces out the starts of new calls.
    """
    if concurrency <= 1:
        for item in items:
            try:
                yield item, call(item), None
            except Exception as exc:  # noqa: BLE001
                yield item, None, exc
            if delay:
                time.sleep(delay)
        return

    pending = iter(items)
    running: dict[Future, T] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        try:
            while True:
                while len(running) < concurrency:
                    item = next(pending, _DONE)
                    if item is _DONE:
                        break
                    running[pool.submit(call, item)] = item
                    if delay:
                        time.sleep(delay)
                if not running:
                    return
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    item = running.pop(future)
                    error = future.exception()
                    if error is None:
                        yield item, future.result(), None
                    elif isinstance(error, Exception):
                        yield item, None, error
                    else:
                        raise error
        finally:
            for future in running:
                future.cancel()


_DONE: Any = object()

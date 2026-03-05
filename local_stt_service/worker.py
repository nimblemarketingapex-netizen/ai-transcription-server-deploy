from __future__ import annotations

from rq import Worker

from .config import settings
from .redis_store import get_redis


def main() -> None:
    redis_conn = get_redis(decode_responses=False)
    queues = [settings.QUEUE_SHORT, settings.QUEUE_MID, settings.QUEUE_LONG]
    worker = Worker(queues, connection=redis_conn)
    worker.work(logging_level=settings.LOG_LEVEL)


if __name__ == "__main__":
    main()

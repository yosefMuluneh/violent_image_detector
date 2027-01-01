from functools import lru_cache

from redis import Redis
from rq import Queue

from services.config import get_redis_url


@lru_cache(maxsize=1)
def get_redis_connection() -> Redis:
    return Redis.from_url(
        get_redis_url(),
        socket_connect_timeout=10,
        socket_timeout=10,
        health_check_interval=30,
    )


def get_video_queue() -> Queue:
    return Queue(
        name="video-processing",
        connection=get_redis_connection(),
        default_timeout=900,
    )

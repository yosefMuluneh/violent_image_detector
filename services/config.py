import os

from dotenv import load_dotenv

load_dotenv()


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def get_redis_url() -> str:
    url = os.getenv("REDIS_URL")
    if not url:
        raise RuntimeError("REDIS_URL is not configured.")
    return url


def get_job_max_attempts() -> int:
    value = int(os.getenv("JOB_MAX_ATTEMPTS", "3"))
    if value < 1:
        raise ValueError("JOB_MAX_ATTEMPTS must be at least 1.")
    return value


def get_job_lease_seconds() -> int:
    value = int(os.getenv("JOB_LEASE_SECONDS", "120"))
    if value < 30:
        raise ValueError("JOB_LEASE_SECONDS must be at least 30.")
    return value


def get_heartbeat_seconds() -> int:
    value = int(os.getenv("JOB_HEARTBEAT_SECONDS", "20"))
    if value < 5:
        raise ValueError("JOB_HEARTBEAT_SECONDS must be at least 5.")
    if value >= get_job_lease_seconds():
        raise ValueError("JOB_HEARTBEAT_SECONDS must be less than JOB_LEASE_SECONDS.")
    return value

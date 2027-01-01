import uuid
from pathlib import Path

from fastapi import UploadFile


class UploadTooLargeError(Exception):
    pass


async def save_upload(
    file: UploadFile,
    suffix: str,
    upload_dir: Path,
    max_bytes: int,
) -> tuple[str, int]:
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Never use the client-provided filename as the storage filename.
    storage_key = f"{uuid.uuid4()}{suffix}"
    destination = upload_dir / storage_key
    total_bytes = 0

    try:
        with destination.open("xb") as output:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)

                if total_bytes > max_bytes:
                    raise UploadTooLargeError

                output.write(chunk)

        if total_bytes == 0:
            raise ValueError("Uploaded video is empty.")

        return storage_key, total_bytes

    except Exception:
        destination.unlink(missing_ok=True)
        raise


def delete_upload(storage_key: str, upload_dir: Path) -> None:
    # Only allow deleting files directly inside our configured upload directory.
    root = upload_dir.resolve()
    destination = (root / storage_key).resolve()

    if destination.parent != root:
        raise ValueError("Invalid storage key.")

    destination.unlink(missing_ok=True)

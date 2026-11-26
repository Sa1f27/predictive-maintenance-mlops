"""Download the dataset once, resume interrupted transfers, and refuse any file whose checksum does not match."""

import hashlib
import ssl
from pathlib import Path

import httpx
import truststore
from rich.progress import BarColumn, DownloadColumn, Progress, TransferSpeedColumn

from predmaint.data.manifest import FILES, DataFile

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def is_valid(path: Path, file: DataFile) -> bool:
    return path.exists() and path.stat().st_size == file.size and sha256_of(path) == file.sha256


def fetch(file: DataFile, dest_dir: Path, client: httpx.Client, progress: Progress) -> Path:
    """Fetch one file into dest_dir. A partial .part file is resumed with an HTTP Range request."""
    target = dest_dir / file.name
    if is_valid(target, file):
        return target

    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    task = progress.add_task(file.name, total=file.size, completed=have)

    with client.stream("GET", file.url, headers=headers, follow_redirects=True) as response:
        response.raise_for_status()
        if have and response.status_code != httpx.codes.PARTIAL_CONTENT:
            have = 0  # the server ignored the range: start over
            progress.update(task, completed=0)
        with part.open("ab" if have else "wb") as out:
            for chunk in response.iter_bytes(CHUNK):
                out.write(chunk)
                progress.advance(task, len(chunk))

    if part.stat().st_size != file.size or sha256_of(part) != file.sha256:
        part.unlink()
        raise RuntimeError(f"{file.name}: size or checksum does not match the manifest; the partial file was removed")
    part.replace(target)
    return target


def download_all(dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    columns = (*Progress.get_default_columns()[:1], BarColumn(), DownloadColumn(), TransferSpeedColumn())
    # The operating system's certificate store, so corporate or antivirus TLS inspection is trusted as in the browser.
    tls = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), verify=tls) as client, Progress(*columns) as progress:
        return [fetch(f, dest_dir, client, progress) for f in FILES]

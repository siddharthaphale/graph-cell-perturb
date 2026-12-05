"""Read dataset metadata and load verified source files."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from graphperturb.utils.paths import DATA_DIR, REPOSITORY_DATA_DIR

TAHOE_REPO = "tahoebio/Tahoe-100M"
TAHOE_REVISION = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"


def load_dataset_metadata(
    dataset_id: str | None = None, *, manifest_path: str | Path | None = None
) -> dict:
    """Read a dataset's source metadata or the complete dataset manifest.

    Args:
        dataset_id (str | None): Dataset identifier, or all metadata when omitted.
        manifest_path (str | Path | None): Manifest location, or the repository default.

    Returns:
        dict: Dataset record, or the full manifest when no identifier is supplied.
    """
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else REPOSITORY_DATA_DIR / "source_registry.json"
    )
    manifest = json.loads(path.read_text())
    if dataset_id is None:
        return manifest
    records = [entry for entry in manifest["datasets"] if entry["id"] == dataset_id]
    if len(records) != 1:
        raise ValueError(f"Expected one dataset record for {dataset_id!r}.")
    return records[0]


def _download_source(source: dict, path: Path) -> None:
    """Verify a temporary download before publishing it at its final path.

    Args:
        source (dict): URL, expected digest, and descriptive source metadata.
        path (Path): Destination for the verified download.

    Returns:
        None: Write the verified source file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {source['name']} ({source['size_bytes'] / 1024**2:.1f} MiB)")
    request = Request(source["url"], headers={"User-Agent": "graphperturb-research/0.1"})
    try:
        with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if not _matches_source_checksums(source, temporary):
            raise ValueError(f"Downloaded checksum does not match the manifest: {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _matches_source_checksums(source: dict, path: Path) -> bool:
    """Verify registered SHA-256 or publisher-supplied MD5 file identities.

    Args:
        source (dict): Manifest file record containing at least one supported digest.
        path (Path): Existing file to check without modifying it.

    Returns:
        bool: Whether every registered supported digest matches the file.
    """
    checksums = {name: source[name] for name in ("sha256", "md5") if name in source}
    if not checksums:
        raise ValueError("A source needs a registered SHA-256 or MD5 checksum.")
    for algorithm, expected in checksums.items():
        width = 64 if algorithm == "sha256" else 32
        if not isinstance(expected, str) or re.fullmatch(rf"[0-9a-f]{{{width}}}", expected) is None:
            raise ValueError(f"Invalid registered {algorithm} checksum for {source['name']}.")
        # Figshare publishes MD5 for its immutable file IDs. This verifies source
        # identity; it does not use MD5 as a cryptographic authentication primitive.
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual != expected:
            return False
    return True


def load_dataset_files(
    dataset_id: str,
    *,
    data_dir: str | Path = DATA_DIR,
    manifest_path: str | Path | None = None,
    download: bool = True,
) -> dict[str, Path]:
    """Locate verified source files and download missing originals when permitted.

    Args:
        dataset_id (str): Dataset identifier in the source manifest.
        data_dir (str | Path): Root containing downloaded or derived dataset files.
        manifest_path (str | Path | None): Manifest location, or the repository default.
        download (bool): Whether missing original sources may be downloaded.

    Returns:
        dict[str, Path]: Source names mapped to verified file paths.
    """
    data_dir = Path(data_dir).resolve()
    paths = {}
    for source in load_dataset_metadata(dataset_id, manifest_path=manifest_path)["files"]:
        path = (data_dir / source["path"]).resolve()
        if not path.is_relative_to(data_dir):
            raise ValueError(f"Source path escapes the data directory: {source['path']}")
        if not path.exists():
            if source.get("derived", False):
                raise FileNotFoundError(
                    f"Missing derived source {path} for {dataset_id!r}. "
                    "Restore the registered artifact from retained storage."
                )
            if not download:
                raise FileNotFoundError(f"Missing {path}; call with download=True to fetch it.")
            _download_source(source, path)
        if not _matches_source_checksums(source, path):
            raise ValueError(f"Checksum mismatch: {path}. Existing file was left unchanged.")
        paths[source["name"]] = path
    return paths

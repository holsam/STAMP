'''
STAMP: input/output utilities
'''

# Import external dependencies
import shutil, tarfile
from pathlib import Path

# Import STAMP objects
from stamp.utils.log import log

# cleanup_raw: unless keep_raw, tar+gzip '<output_dir>/raw' to 'raw.tar.gz' next to it, leaving out directories named in exclude, then delete it and log under label
def cleanup_raw(output_dir: Path, *, keep_raw: bool, label: str, exclude: tuple[str, ...] = (), compresslevel: int = 9) -> Path | None:
    if keep_raw:
        return None
    directory = output_dir / 'raw'
    if not directory.is_dir():
        return None
    archive_path = directory.with_suffix(directory.suffix + '.tar.gz')

    # _skip: drop excluded directories (and so their contents) from the archive
    def _skip(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if info.isdir() and Path(info.name).name in exclude else info

    with tarfile.open(archive_path, 'w:gz', compresslevel=compresslevel) as tar:
        tar.add(directory, arcname=directory.name, filter=_skip)
    shutil.rmtree(directory)
    log.info(f'Archived {label} to {archive_path}')
    return archive_path

# resolve_output_dir: append stamp/<command> to supplied output dir
def resolve_output_dir(output_dir: Path, command: str, track: str | None = None) -> Path:
    base = output_dir / 'stamp' / command
    return Path(f'{base}_{track}') if track else base

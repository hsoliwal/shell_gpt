import json
import re
import stat
from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Generator, no_type_check


class Cache:
    """
    Decorator class that adds caching functionality to a function.
    """

    def __init__(self, length: int, cache_path: Path) -> None:
        """
        Initialize the Cache decorator.

        :param length: Integer, maximum number of cache files to keep.
        """
        self.length = length
        self.cache_path = cache_path
        self.cache_path.mkdir(parents=True, exist_ok=True)

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """
        The Cache decorator.

        :param func: The function to cache.
        :return: Wrapped function with caching.
        """

        def wrapper(*args: Any, **kwargs: Any) -> Generator[str, None, None]:
            # Bypass before key creation, lookup, writes or eviction.
            if not kwargs["caching"]:
                kwargs.pop("caching")
                yield from func(*args, **kwargs)
                return

            # Keep the legacy enabled-cache key, including the caching flag.
            key = md5(json.dumps((args[1:], kwargs)).encode("utf-8")).hexdigest()
            file = self.cache_path / key
            kwargs.pop("caching")
            if self._require_regular_or_missing(file):
                try:
                    cached = file.read_text(encoding="utf-8")
                except FileNotFoundError:
                    # Another cache user may have evicted the entry.
                    pass
                else:
                    yield cached
                    return
            result = ""
            for i in func(*args, **kwargs):
                result += i
                yield i
            if "@FunctionCall" not in result:
                self._publish(file, result)
            self._delete_oldest_files(self.length)  # type: ignore

        return wrapper

    @staticmethod
    def _require_regular_or_missing(file: Path) -> bool:
        """Reject observed aliases and non-regular entries at the exact cache key."""
        try:
            state = file.lstat()
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(state.st_mode):
            raise OSError(f"Non-regular request cache entry: {file}")
        return True

    def _publish(self, file: Path, result: str) -> None:
        """Write privately, then replace the exact cache key only on success."""
        # Same-directory staging keeps the final rename on the same filesystem.
        with TemporaryDirectory(prefix=".cache-render-", dir=self.cache_path) as stage:
            output = Path(stage) / "output"
            output.write_text(result, encoding="utf-8")
            self._require_regular_or_missing(output)
            self._require_regular_or_missing(file)
            output.replace(file)

    @no_type_check
    def _delete_oldest_files(self, max_files: int) -> None:
        """
        Class method to delete the oldest cached files in the CACHE_DIR folder.

        :param max_files: Integer, the maximum number of files to keep in the CACHE_DIR folder.
        """
        # Only regular entries in the legacy lowercase MD5 namespace count.
        # Stages, directories, aliases and unrelated files are not cache entries.
        entries = []
        for file in self.cache_path.iterdir():
            if re.fullmatch(r"[0-9a-f]{32}", file.name) is None:
                continue
            try:
                state = file.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(state.st_mode):
                entries.append((file, state.st_mtime))
        # Keep the existing oldest-first ordering among owned entries.
        files = [file for file, _ in sorted(entries, key=lambda entry: entry[1])]
        # Delete the oldest files if the number of files exceeds the limit.
        if len(files) > max_files:
            num_files_to_delete = len(files) - max_files
            for i in range(num_files_to_delete):
                files[i].unlink(missing_ok=True)

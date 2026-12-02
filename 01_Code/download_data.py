"""Download the historical MoneyPuck archive linked from its data page."""

from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xg_utils.config import HISTORICAL_STEM, RAW_DIR


def main():
    for extension in (".csv", ".zip"):
        existing = RAW_DIR / (HISTORICAL_STEM + extension)
        if existing.is_file():
            print(f"Using existing file: {existing}")
            return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / (HISTORICAL_STEM + ".zip")
    url = f"https://peter-tanner.com/moneypuck/downloads/{archive.name}"
    with TemporaryDirectory(dir=RAW_DIR) as temporary:
        partial = Path(temporary) / archive.name
        with urlopen(url, timeout=120) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        with ZipFile(partial) as downloaded:
            if downloaded.namelist() != [f"{HISTORICAL_STEM}.csv"] or downloaded.testzip():
                raise ValueError(f"Invalid archive from {url}")
        partial.replace(archive)
    print(f"Downloaded {archive}")


if __name__ == "__main__":
    main()

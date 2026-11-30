"""
Download the Norkyst hindcast (MET Norway, NorKyst v3, fixed depth levels), one
NetCDF file per day, to norkyst_hist_path (ExperimentConfig.json).

Model information: https://ocean.met.no/models
THREDDS catalog: https://thredds.met.no/thredds/catalog/romshindcast/norkyst_v3/zdepth/catalog.html

Files that already exist with the same size as on the server are skipped, so the
script can be re-run to complete or repair a download.
"""
import os
import sys
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import RequestException
from tqdm import tqdm
from urllib3.util.retry import Retry
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, NORKYST_DIR  # noqa: E402  # pylint: disable=wrong-import-position


def make_session():
    """HTTP session that retries transient server errors."""
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_file(session, url, dest, chunk_size=8192, timeout=30):
    """
    Download url to a temporary file, check its size, then move it to dest.

    :raises RequestException: network problems
    :raises ValueError: the file size differs from the content-length header
    """
    temp_dest = dest + ".part"
    with session.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0) or 0)
        with open(temp_dest, "wb") as f, tqdm(desc=os.path.basename(dest),
                                              total=total_size or None, unit="iB",
                                              unit_scale=True, unit_divisor=1024) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    if total_size > 0 and os.path.getsize(temp_dest) != total_size:
        os.remove(temp_dest)
        raise ValueError(f"Size mismatch for {url}")
    os.replace(temp_dest, dest)


def is_complete(session, url, path):
    """True if path exists and has the size of the file on the server."""
    if not os.path.exists(path):
        return False
    try:
        head = session.head(url, timeout=10)
    except RequestException as err:
        print(f"HEAD request failed for {url}: {err}")
        return False
    remote_size = int(head.headers.get("content-length", 0) or 0)
    return head.status_code == 200 and os.path.getsize(path) == remote_size > 0


def main():
    """Download every day of norkyst_download_period."""
    os.makedirs(NORKYST_DIR, exist_ok=True)
    session = make_session()
    for date in pd.date_range(*CONFIG["norkyst_download_period"], freq="D"):
        url = CONFIG["norkyst_url"].format(date=date)
        path_out = os.path.join(NORKYST_DIR, url.rsplit("/", maxsplit=1)[-1])
        if is_complete(session, url, path_out):
            print("Already downloaded:", path_out)
            continue
        try:
            download_file(session, url, path_out)
            print("Downloaded:", path_out)
        except (RequestException, ValueError, OSError) as err:
            # keep going: the missing days are retried when the script is run again
            print(f"Failed to download {url}: {err}")


if __name__ == "__main__":
    main()

"""Optional local Chinese sentence encoder. No image or text is sent to a service."""

from concurrent.futures import ThreadPoolExecutor

import requests

from advance import OUT, save, sha

REV = "7999e1d3359715c523056ef9478215996d62a620"
DIR = OUT / "zh"


def download(name):
    dst = DIR / name
    for host in ["hf-mirror.com", "huggingface.co", "hf-mirror.com"]:
        try:
            with requests.get(
                "https://"
                + host
                + "/BAAI/bge-small-zh-v1.5/resolve/"
                + REV
                + "/"
                + name,
                stream=True,
                timeout=(12, 85),
            ) as r:
                r.raise_for_status()
                step = dst.with_suffix(".partial")
                with step.open("wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
                if step.stat().st_size < (
                    50000000 if name == "model.safetensors" else 128
                ):
                    raise ValueError("too short")
                step.replace(dst)
                print(name, dst.stat().st_size, sha(dst), flush=True)
                return sha(dst)
        except (OSError, ValueError, requests.RequestException) as e:
            print(name, host, type(e).__name__, str(e)[:70], flush=True)
    raise ValueError(name)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    files = ["model.safetensors", "config.json", "vocab.txt"]
    with ThreadPoolExecutor(3) as ex:
        save(DIR / "pins.json", dict(zip(files, ex.map(download, files))))

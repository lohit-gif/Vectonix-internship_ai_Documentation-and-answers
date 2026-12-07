"""Utility to download the 5 publicly available arXiv papers for Milestone 4 evaluation."""

from pathlib import Path
import urllib.request

PAPERS: dict[str, str] = {
    "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762.pdf",
    "bert_devlin_2018.pdf": "https://arxiv.org/pdf/1810.04805.pdf",
    "dpr_karpukhin_2020.pdf": "https://arxiv.org/pdf/2004.04906.pdf",
    "lora_hu_2021.pdf": "https://arxiv.org/pdf/2106.09685.pdf",
    "rag_lewis_2020.pdf": "https://arxiv.org/pdf/2005.11401.pdf",
}


def download_all(target_dir: str | Path = "benchmarks/papers") -> list[Path]:
    """Download any missing benchmark PDFs from arXiv."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename, url in PAPERS.items():
        dest = out_dir / filename
        if not dest.exists():
            print(f"Downloading {filename} from {url}...")
            urllib.request.urlretrieve(url, dest)
        saved.append(dest)
    return saved


if __name__ == "__main__":
    paths = download_all()
    print(f"Prepared {len(paths)} benchmark PDFs in benchmarks/papers/.")

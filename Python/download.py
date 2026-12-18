"""Download the three pinned, official GigaAM-v4 checkpoints."""

from pathlib import Path

from huggingface_hub import snapshot_download


REVISIONS = {
    "rnnt": "9fe3ebf50c9e0cce5eed60d546938632238b6a96",
    "ctc": "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b",
    "ssl": "8cca5e0d838d3423ff7a9dcc516c58b529dc3188",
}

if __name__ == "__main__":
    for name, revision in REVISIONS.items():
        directory = Path(__file__).resolve().parent / "models" / name
        snapshot_download(
            "ai-sage/GigaAM-v4",
            revision=revision,
            local_dir=directory,
            allow_patterns=["LICENSE", "config.json", "modeling_gigaam.py",
                            "model.safetensors", "*tokenizer.model"],
        )
        (directory / "revision.txt").write_text(revision + "\n", encoding="utf-8")

import glob
import json
from pathlib import Path

from tqdm import tqdm

DATA_ROOT = Path("/Users/dalaolee/SliverBullet/data")
OUTPUT_PRETRAIN_DATA = DATA_ROOT / "seq_monkey_datawhale.jsonl"
OUTPUT_SFT_DATA = DATA_ROOT / "BelleGroup_sft.jsonl"


def split_text(text: str, chunk_size: int = 512):
    """Split text into fixed-size chunks."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def find_pretrain_file() -> Path:
    candidates = sorted(DATA_ROOT.glob("*.jsonl"))
    for p in candidates:
        if "mobvoi" in p.name or "general_open_corpus" in p.name:
            return p
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No pretrain .jsonl found under: {DATA_ROOT}")


def find_sft_file() -> Path:
    candidates = sorted(glob.glob(str(DATA_ROOT / "BelleGroup" / "**" / "*.json"), recursive=True))
    if not candidates:
        raise FileNotFoundError(f"No SFT .json found under: {DATA_ROOT / 'BelleGroup'}")
    return Path(candidates[0])


def convert_message(data):
    """Convert raw Belle format to chat format."""
    message = [{"role": "system", "content": "你是一个AI助手"}]
    for item in data:
        if item.get("from") == "human":
            message.append({"role": "user", "content": item.get("value", "")})
        elif item.get("from") == "assistant":
            message.append({"role": "assistant", "content": item.get("value", "")})
    return message


def main():
    pretrain_data = find_pretrain_file()
    sft_data = find_sft_file()

    print(f"[Pretrain input] {pretrain_data}")
    print(f"[SFT input] {sft_data}")
    print(f"[Pretrain output] {OUTPUT_PRETRAIN_DATA}")
    print(f"[SFT output] {OUTPUT_SFT_DATA}")

    # 1) Process pretrain dataset
    with OUTPUT_PRETRAIN_DATA.open("w", encoding="utf-8") as pretrain_out:
        with pretrain_data.open("r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Processing lines in {pretrain_data.name}", leave=False):
                record = json.loads(line)
                text = record.get("text", "")
                for chunk in split_text(text):
                    pretrain_out.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")

    # 2) Process SFT dataset
    with OUTPUT_SFT_DATA.open("w", encoding="utf-8") as sft_out:
        with sft_data.open("r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Processing SFT", unit="lines"):
                item = json.loads(line)
                message = convert_message(item.get("conversations", []))
                sft_out.write(json.dumps(message, ensure_ascii=False) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()

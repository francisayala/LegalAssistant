
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "datasets"

TARGETS = {
    "train_C.jsonl": [27, 31],
    "train_D.jsonl": [31, 44],
}


def main():
    for filename, indexes in TARGETS.items():
        path = DATA / filename

        print("\n" + "=" * 75)
        print(filename)
        print("=" * 75)

        with path.open(encoding="utf-8") as file:
            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        for index in indexes:
            record = records[index - 1]

            print(f"\n{'-' * 60}")
            print(f"REGISTRO {index}")
            print("-" * 60)

            for message in record.get("messages", []):
                role = message.get("role", "unknown")
                content = message.get("content", "")

                print(f"\n[{role.upper()}]")
                print(content)

    print("\nInspección terminada. No se modificaron archivos.")


if __name__ == "__main__":
    main()

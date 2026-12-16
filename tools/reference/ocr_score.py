import argparse
import json
from pathlib import Path
import unicodedata


def canonical(text):
    # Keep spacing and line breaks apart from the CLI's final line terminator.
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n")).removesuffix("\n")


def distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, a in enumerate(expected, 1):
        current = [i]
        for j, b in enumerate(actual, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("expected", type=Path)
    parser.add_argument("q8_directory", type=Path)
    parser.add_argument("bf16_directory", type=Path)
    args = parser.parse_args()
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    print("fixture\tchars\tQ8_edits\tQ8_CER\tBF16_edits\tBF16_CER\tQ8_vs_BF16_edits")
    chars = q8_total = bf16_total = pair_total = 0
    for name, reference in expected.items():
        target = canonical(reference)
        if not target:
            raise ValueError(f"{name}: ground truth is empty")
        filename = f"{name}.txt"
        q8 = canonical((args.q8_directory / filename).read_text(encoding="utf-8"))
        bf16 = canonical((args.bf16_directory / filename).read_text(encoding="utf-8"))
        q8_edits = distance(target, q8)
        bf16_edits = distance(target, bf16)
        pair_edits = distance(q8, bf16)
        print(f"{name}\t{len(target)}\t{q8_edits}\t{q8_edits / len(target):.2%}\t"
              f"{bf16_edits}\t{bf16_edits / len(target):.2%}\t{pair_edits}")
        chars += len(target)
        q8_total += q8_edits
        bf16_total += bf16_edits
        pair_total += pair_edits
    if not chars:
        raise ValueError("no ground-truth characters")
    print(f"total\t{chars}\t{q8_total}\t{q8_total / chars:.2%}\t"
          f"{bf16_total}\t{bf16_total / chars:.2%}\t{pair_total}")


if __name__ == "__main__":
    main()

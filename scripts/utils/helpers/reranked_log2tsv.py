import re
import ast
import argparse
from pathlib import Path

# Fixed input/output directories
INPUT_DIR = Path("data/reranked/log")
OUTPUT_DIR = Path("data/reranked/tsv")

# Regex patterns to extract user id and reranked list
user_pattern = re.compile(r"user:\s*(\S+)")
reranked_pattern = re.compile(r"reranked_list:\s*(\[.*\])")


def main(input_name: str) -> None:
    """
    Convert a reranked log file into a TSV file.

    The input file is read from the fixed directory:
        data/reranked/log/

    The output file is written to:
        data/reranked/tsv/

    The output file name is derived from the input file name by
    replacing the `.log` extension with `.tsv`.

    Each row of the output TSV has the following format:
        user_id <TAB> item_id <TAB> position

    where `position` is assigned from N down to 1
    (e.g. 20 is the first item in the reranked list).

    Parameters
    ----------
    input_name : str
        Name of the input `.log` file (not the full path).
    """
    input_path = INPUT_DIR / input_name

    if input_path.suffix != ".log":
        raise ValueError("Input file must have .log extension")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_name = input_path.stem + ".tsv"
    output_path = OUTPUT_DIR / output_name

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with input_path.open("r") as fin, output_path.open("w") as fout:
        current_user = None

        for line in fin:
            line = line.strip()

            # Match user id
            user_match = user_pattern.match(line)
            if user_match:
                current_user = user_match.group(1)
                continue

            # Match reranked list
            reranked_match = reranked_pattern.match(line)
            if reranked_match and current_user:
                try:
                    reranked_list = ast.literal_eval(reranked_match.group(1))
                except (ValueError, SyntaxError):
                    # Skip malformed lists
                    continue

                # Write TSV rows: position N -> 1
                for position, item_id in zip(
                    range(len(reranked_list), 0, -1),
                    reranked_list
                ):
                    fout.write(f"{current_user}\t{item_id}\t{position}\n")

    print(f"Written: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert reranked log file to TSV"
    )

    parser.add_argument(
        "input",
        help="Input .log file name (inside data/reranked/log)"
    )

    args = parser.parse_args()
    main(args.input)


from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

file_path = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "MOT testing data results (2024)"
    / "test_result_202401.csv"
)

total_lines = 0
lines_with_escaped_quotes = 0

examples = []

with open(file_path, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        total_lines += 1

        if '\\"' in line:
            lines_with_escaped_quotes += 1

            if len(examples) < 10:
                examples.append((line_number, line.strip()))

print("========== CSV FORMAT AUDIT ==========")
print("Total lines:", total_lines)
print("Lines containing escaped quotes:", lines_with_escaped_quotes)

print("\nExamples:")

for line_number, line in examples:
    print(f"\nLine {line_number}:")
    print(line)


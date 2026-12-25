import os
import re
from datasets import load_dataset


def build_corpus(
    output_path: str = "data/raw_corpus.txt", target_words: int = 2_000_000
):
  os.makedirs(os.path.dirname(output_path), exist_ok=True)

  print("Downloading wikitext-2-raw-v1...")
  dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

  cleaned_lines = []
  word_count = 0

  # Combine all splits so you can create your own 70/10/20 split later
  for split in ["train", "validation", "test"]:
    for entry in dataset[split]:
      line = entry["text"].strip()

      # Skip blank lines and Wikipedia section headings
      if not line or (line.startswith("=") and line.endswith("=")):
        continue

      # Clean WikiText-specific punctuation artifacts
      line = (
          line.replace(" @-@ ", "-")
          .replace(" @,@ ", ",")
          .replace(" @.@ ", ".")
      )

      # Normalize spacing
      line = re.sub(r"\s+", " ", line)

      words_in_line = len(line.split())
      if word_count + words_in_line > target_words:
        break

      cleaned_lines.append(line)
      word_count += words_in_line

    if word_count >= target_words:
      break

  with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(cleaned_lines))

  print(f"Done! Saved to {output_path}")
  print(f"Total paragraphs: {len(cleaned_lines):,}")
  print(f"Total words:      {word_count:,}")


if __name__ == "__main__":
  build_corpus()
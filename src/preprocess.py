from collections import Counter
import re
import nltk

# Ensure sentence tokenizer is available
try:
  nltk.data.find("tokenizers/punkt_tab")
except LookupError:
  nltk.download("punkt_tab", quiet=True)

START_TOKEN = "<s>"
END_TOKEN = "</s>"
UNK_TOKEN = "<UNK>"


def load_and_split_corpus(
    file_path: str = "data/raw_corpus.txt",
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
):
  """Reads raw_corpus.txt, splits into sentences, and partitions 70/10/20."""
  with open(file_path, "r", encoding="utf-8") as f:
    paragraphs = [line.strip() for line in f if line.strip()]

  sentences = []
  for para in paragraphs:
    for sent in nltk.sent_tokenize(para):
      # Lowercase and tokenize using split() (WikiText punctuation is already spaced)
      tokens = sent.lower().split()
      if len(tokens) >= 2:
        sentences.append(tokens)

  total = len(sentences)
  train_end = int(total * train_ratio)
  val_end = int(total * (train_ratio + val_ratio))

  train_sents = sentences[:train_end]
  val_sents = sentences[train_end:val_end]
  test_sents = sentences[val_end:]

  return train_sents, val_sents, test_sents


def build_vocab(train_sents: list[list[str]], max_vocab_size: int = 10_000):
  """Builds vocabulary from the training set only."""
  counter = Counter(token for sent in train_sents for token in sent)
  most_common = [word for word, _ in counter.most_common(max_vocab_size)]
  # Include <UNK> and </s> as predictable tokens
  vocab = set(most_common)
  vocab.add(UNK_TOKEN)
  vocab.add(END_TOKEN)
  return vocab


def prepare_sentences(sents: list[list[str]], vocab: set[str], n: int = 4):
  """Replaces OOV words with <UNK> and pads each sentence for n-gram modeling."""
  pad = [START_TOKEN] * (n - 1)
  prepared = []
  for sent in sents:
    mapped = [w if w in vocab else UNK_TOKEN for w in sent]
    prepared.append(pad + mapped + [END_TOKEN])
  return prepared


def get_datasets(
    file_path: str = "data/raw_corpus.txt", max_vocab_size: int = 10_000
):
  train_raw, val_raw, test_raw = load_and_split_corpus(file_path)
  vocab = build_vocab(train_raw, max_vocab_size=max_vocab_size)

  train_data = prepare_sentences(train_raw, vocab, n=4)
  val_data = prepare_sentences(val_raw, vocab, n=4)
  test_data = prepare_sentences(test_raw, vocab, n=4)

  return train_data, val_data, test_data, vocab


if __name__ == "__main__":
  train_data, val_data, test_data, vocab = get_datasets()
  print(f"Train sentences: {len(train_data):,}")
  print(f"Val sentences:   {len(val_data):,}")
  print(f"Test sentences:  {len(test_data):,}")
  print(f"Vocab size (V):  {len(vocab):,}")
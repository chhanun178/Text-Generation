from collections import Counter, defaultdict
import random
from preprocess import END_TOKEN, START_TOKEN, UNK_TOKEN


class Backoff4GramLM:

  def __init__(self):
    # counts[n][context_tuple][word] = frequency
    self.counts = {n: defaultdict(Counter) for n in range(1, 5)}
    self.context_totals = {n: defaultdict(int) for n in range(1, 5)}

  def fit(self, train_sents: list[list[str]]):
    for sent in train_sents:
      for i in range(3, len(sent)):
        word = sent[i]
        for n in range(1, 5):
          ctx = tuple(sent[i - n + 1 : i])  # () for 1-gram, (w-1,) for 2-gram, etc.
          self.counts[n][ctx][word] += 1
          self.context_totals[n][ctx] += 1

  def prob(self, word: str, context: tuple[str, str, str]) -> float:
    """Unsmoothed backoff probability P(word | w_{i-3}, w_{i-2}, w_{i-1})."""
    for n in (4, 3, 2, 1):
      ctx = context[4 - n :] if n > 1 else ()
      word_count = self.counts[n][ctx].get(word, 0)
      if word_count > 0:
        return word_count / self.context_totals[n][ctx]
    return 1e-12  # Safety fallback (should not trigger when <UNK> is in training set)

  def generate(self, max_words: int = 30, seed: int | None = None) -> str:
    """Generates a sentence by backing off to the highest-order seen context."""
    rng = random.Random(seed)
    tokens = [START_TOKEN, START_TOKEN, START_TOKEN]

    for _ in range(max_words):
      ctx3 = tuple(tokens[-3:])
      next_word = END_TOKEN

      for n in (4, 3, 2, 1):
        ctx = ctx3[4 - n :] if n > 1 else ()
        candidates = self.counts[n].get(ctx)
        if candidates:
          # Filter out <UNK> during generation so text stays readable
          words = [w for w in candidates.keys() if w != UNK_TOKEN]
          weights = [candidates[w] for w in words]
          if words:
            next_word = rng.choices(words, weights=weights, k=1)[0]
            break

      if next_word == END_TOKEN:
        break
      tokens.append(next_word)

    return " ".join(tokens[3:])
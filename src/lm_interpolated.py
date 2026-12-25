from collections import Counter, defaultdict
import random
from preprocess import END_TOKEN, START_TOKEN, UNK_TOKEN


class Interpolated4GramLM:

  def __init__(
      self,
      vocab: set[str],
      k: float = 0.01,
      lambdas: tuple[float, float, float, float] = (0.1, 0.2, 0.3, 0.4),
  ):
    """lambdas = (lambda_1, lambda_2, lambda_3, lambda_4) must sum to 1.0."""
    if abs(sum(lambdas) - 1.0) > 1e-6:
      raise ValueError("Lambdas must sum to 1.0")
    self.vocab = sorted(vocab)
    self.V = len(self.vocab)
    self.k = k
    self.lambdas = lambdas  # (l1, l2, l3, l4)

    self.counts = {n: defaultdict(Counter) for n in range(1, 5)}
    self.context_totals = {n: defaultdict(int) for n in range(1, 5)}

  def fit(self, train_sents: list[list[str]]):
    for sent in train_sents:
      for i in range(3, len(sent)):
        word = sent[i]
        for n in range(1, 5):
          ctx = tuple(sent[i - n + 1 : i])
          self.counts[n][ctx][word] += 1
          self.context_totals[n][ctx] += 1

  def set_hyperparams(
      self, k: float, lambdas: tuple[float, float, float, float]
  ):
    """Updates k and lambdas without needing to recount n-grams."""
    if abs(sum(lambdas) - 1.0) > 1e-6:
      raise ValueError("Lambdas must sum to 1.0")
    self.k = k
    self.lambdas = lambdas

  def _add_k_prob(self, n: int, ctx: tuple[str, ...], word: str) -> float:
    count_w = self.counts[n][ctx].get(word, 0)
    total_ctx = self.context_totals[n].get(ctx, 0)
    return (count_w + self.k) / (total_ctx + self.k * self.V)

  def prob(self, word: str, context: tuple[str, str, str]) -> float:
    l1, l2, l3, l4 = self.lambdas
    p1 = self._add_k_prob(1, (), word)
    p2 = self._add_k_prob(2, context[2:], word)
    p3 = self._add_k_prob(3, context[1:], word)
    p4 = self._add_k_prob(4, context, word)
    return l1 * p1 + l2 * p2 + l3 * p3 + l4 * p4

  def generate(
      self, max_words: int = 30, top_k: int = 50, seed: int | None = None
  ) -> str:
    """Generates text using top-k sampling from the interpolated distribution."""
    rng = random.Random(seed)
    tokens = [START_TOKEN, START_TOKEN, START_TOKEN]
    gen_vocab = [w for w in self.vocab if w != UNK_TOKEN]

    for _ in range(max_words):
      ctx = tuple(tokens[-3:])
      scored = [(w, self.prob(w, ctx)) for w in gen_vocab]
      # Keep top_k most likely words to avoid noisy long-tail smoothing samples
      scored.sort(key=lambda x: x[1], reverse=True)
      top_candidates = scored[:top_k]

      words = [w for w, _ in top_candidates]
      weights = [p for _, p in top_candidates]
      next_word = rng.choices(words, weights=weights, k=1)[0]

      if next_word == END_TOKEN:
        break
      tokens.append(next_word)

    return " ".join(tokens[3:])
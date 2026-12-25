import math
from lm_backoff import Backoff4GramLM
from lm_interpolated import Interpolated4GramLM
from preprocess import get_datasets


def compute_perplexity(model, dataset: list[list[str]]) -> float:
  log_prob_sum = 0.0
  total_tokens = 0

  for sent in dataset:
    for i in range(3, len(sent)):
      ctx = (sent[i - 3], sent[i - 2], sent[i - 1])
      word = sent[i]
      p = model.prob(word, ctx)
      log_prob_sum += math.log(p)
      total_tokens += 1

  return math.exp(-log_prob_sum / total_tokens)


def main():
  print("1. Loading and preprocessing corpus...")
  train_data, val_data, test_data, vocab = get_datasets(
      "data/raw_corpus.txt", max_vocab_size=10_000
  )
  print(
      f"   Train: {len(train_data):,} | Val: {len(val_data):,} | Test:"
      f" {len(test_data):,} | Vocab: {len(vocab):,}\n"
  )

  # --- Train LM1 ---
  print("2. Training LM1 (Unsmoothed Backoff)...")
  lm1 = Backoff4GramLM()
  lm1.fit(train_data)
  lm1_val_pp = compute_perplexity(lm1, val_data)
  print(f"   LM1 Validation Perplexity: {lm1_val_pp:.2f}\n")

  # --- Train & Tune LM2 ---
  print("3. Training & Tuning LM2 (Add-k Smoothed Interpolation)...")
  lm2 = Interpolated4GramLM(vocab)
  lm2.fit(train_data)

  k_candidates = [0.0005, 0.001, 0.01, 0.1, 1.0]
  lambda_candidates = [
      (0.25, 0.25, 0.25, 0.25),
      (0.10, 0.20, 0.30, 0.40),
      (0.15, 0.35, 0.30, 0.20),
      (0.20, 0.40, 0.25, 0.15),
      (0.05, 0.15, 0.30, 0.50),
  ]

  best_val_pp = float("inf")
  best_config = None

  print(f"{'k':<10} {'lambdas (l1, l2, l3, l4)':<28} {'Val Perplexity':<15}")
  print("-" * 55)

  for k in k_candidates:
    for lambdas in lambda_candidates:
      lm2.set_hyperparams(k=k, lambdas=lambdas)
      val_pp = compute_perplexity(lm2, val_data)
      print(f"{k:<10} {str(lambdas):<28} {val_pp:<15.2f}")
      if val_pp < best_val_pp:
        best_val_pp = val_pp
        best_config = (k, lambdas)

  best_k, best_lambdas = best_config
  print(
      f"\n   Best LM2 Config -> k={best_k}, lambdas={best_lambdas} (Val PP:"
      f" {best_val_pp:.2f})\n"
  )
  lm2.set_hyperparams(k=best_k, lambdas=best_lambdas)

  # --- Final Test Set Evaluation ---
  print("4. Evaluating both models on Test Set...")
  lm1_test_pp = compute_perplexity(lm1, test_data)
  lm2_test_pp = compute_perplexity(lm2, test_data)
  print(f"   LM1 (Backoff) Test Perplexity:      {lm1_test_pp:.2f}")
  print(f"   LM2 (Interpolated) Test Perplexity: {lm2_test_pp:.2f}\n")

  # --- Text Generation Comparison ---
  print("5. Sample Generated Texts:")
  print("\n--- LM1 (Unsmoothed Backoff) ---")
  for i in range(3):
    print(f"[{i+1}] {lm1.generate(max_words=25, seed=42 + i)}")

  print("\n--- LM2 (Add-k Interpolated) ---")
  for i in range(3):
    print(f"[{i+1}] {lm2.generate(max_words=25, top_k=50, seed=42 + i)}")


if __name__ == "__main__":
  main()
  
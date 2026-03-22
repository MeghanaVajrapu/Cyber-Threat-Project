import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import os
import math

# Configuration
INPUT_FILE = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
OUTPUT_DIR_1 = r"e:\Cyber_Threat(abstract)\charts\performance"
OUTPUT_DIR_2 = r"e:\Cyber_Threat(abstract)\app\static\charts\performance"
BERT_PATH = r"e:\Cyber_Threat(abstract)\bert_classifier_results\checkpoint-8548"

os.makedirs(OUTPUT_DIR_1, exist_ok=True)
os.makedirs(OUTPUT_DIR_2, exist_ok=True)

def generate_roc_curve(y_true, bert_probs, sbert_probs):
    """Plot and save the ROC curve for both models."""
    plt.figure(figsize=(10, 8))

    # Check validity
    if len(set(y_true)) < 2:
        print("Error: Single class present. Cannot plot ROC.")
        return

    # BERT ROC
    fpr_bert, tpr_bert, _ = roc_curve(y_true, bert_probs)
    roc_auc_bert = auc(fpr_bert, tpr_bert)
    plt.plot(fpr_bert, tpr_bert, color='#ffc107', lw=2.5,
             label=f'BERT (AUC = {roc_auc_bert:.4f})')

    # SBERT ROC
    fpr_sbert, tpr_sbert, _ = roc_curve(y_true, sbert_probs)
    roc_auc_sbert = auc(fpr_sbert, tpr_sbert)
    plt.plot(fpr_sbert, tpr_sbert, color='#0dcaf0', lw=2.5,
             label=f'SBERT (AUC = {roc_auc_sbert:.4f})')

    # Diagonal
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random (AUC = 0.50)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    # Styling (White Mode)
    plt.xlabel('False Positive Rate (1 - Specificity)', color='black', fontsize=13)
    plt.ylabel('True Positive Rate (Sensitivity)', color='black', fontsize=13)
    plt.title(f'ROC Curve: BERT vs SBERT — Full Twitter Dataset ({len(y_true):,} samples)',
              color='black', fontsize=15, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12, facecolor='white', edgecolor='gray')

    plt.gca().set_facecolor('white')
    plt.gcf().set_facecolor('white')
    plt.tick_params(colors='black', labelsize=11)
    plt.grid(alpha=0.3, color='gray', linestyle='--')

    for spine in plt.gca().spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.2)

    plt.tight_layout()

    # Save to both chart directories
    for out_dir in [OUTPUT_DIR_1, OUTPUT_DIR_2]:
        save_path = os.path.join(out_dir, "twitter_roc_curve_full.png")
        plt.savefig(save_path, dpi=150)
        print(f"Saved ROC Curve to {save_path}")
    plt.close()

    # Print AUC summary
    print(f"\n{'='*40}")
    print(f" ROC-AUC Summary (Full Twitter Dataset)")
    print(f"{'='*40}")
    print(f" BERT  AUC: {roc_auc_bert:.4f}")
    print(f" SBERT AUC: {roc_auc_sbert:.4f}")
    print(f"{'='*40}")


def get_full_twitter_probabilities():
    """Load the full tweets_final.csv and compute probabilities for both models."""
    import torch
    from transformers import BertTokenizer, BertForSequenceClassification
    from threat_profiler import ThreatProfiler
    from sentence_transformers import util

    print(f"Loading FULL dataset from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
        # Drop rows with missing text or annotation
        df = df.dropna(subset=['text', 'annotation'])
        # Standardize label: 'threat' -> 1, everything else -> 0
        df['label'] = df['annotation'].apply(lambda x: 1 if str(x).strip().lower() == 'threat' else 0)
        print(f"Total samples after cleaning: {len(df)}")
        print(f"Distribution: {df['label'].sum()} Threats, {len(df) - df['label'].sum()} Safe")
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return [], [], []

    data_texts = df['text'].tolist()
    y_true = df['label'].tolist()

    # ===================== SBERT PROBABILITIES =====================
    print("\n[1/2] Calculating SBERT probabilities for ALL samples...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()

    sbert_probs = []
    # Encode all texts at once (sentence-transformers handles batching internally)
    print("  Encoding all texts with SBERT...")
    all_embeddings = profiler.model.encode(data_texts, convert_to_tensor=True,
                                           show_progress_bar=True, batch_size=128)

    # Compute max cosine similarity against TRAM embeddings in chunks
    chunk_size = 500
    total_chunks = math.ceil(len(all_embeddings) / chunk_size)
    print(f"  Computing cosine similarities in {total_chunks} chunks...")

    for c in range(total_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, len(all_embeddings))
        chunk_embs = all_embeddings[start:end]

        # Batch cosine similarity: (chunk_size, tram_size)
        cos_scores = util.cos_sim(chunk_embs, profiler.tram_embeddings)
        # Max score per sample
        top_scores = torch.max(cos_scores, dim=1).values.cpu().tolist()
        # Clamp to [0, 1]
        sbert_probs.extend([max(0, min(1, s)) for s in top_scores])

        if (c + 1) % 10 == 0 or (c + 1) == total_chunks:
            print(f"    Chunk {c+1}/{total_chunks} done ({end}/{len(all_embeddings)})")

    print(f"  SBERT probabilities computed: {len(sbert_probs)} values")

    # ===================== BERT PROBABILITIES =====================
    print("\n[2/2] Calculating BERT probabilities for ALL samples...")
    bert_probs = []
    try:
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertForSequenceClassification.from_pretrained(BERT_PATH, num_labels=2)
        model.eval()

        batch_size = 64
        total_batches = math.ceil(len(data_texts) / batch_size)
        print(f"  Processing BERT in {total_batches} batches...")

        for i in range(0, len(data_texts), batch_size):
            batch_texts = data_texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                bert_probs.extend(probs[:, 1].tolist())

            batch_num = (i // batch_size) + 1
            if batch_num % 50 == 0 or batch_num == total_batches:
                print(f"    Batch {batch_num}/{total_batches} done")

    except Exception as e:
        print(f"Error evaluating BERT: {e}")
        bert_probs = [0] * len(y_true)

    print(f"  BERT probabilities computed: {len(bert_probs)} values")

    return y_true, bert_probs, sbert_probs


if __name__ == "__main__":
    y_true, bert_probs, sbert_probs = get_full_twitter_probabilities()
    if y_true and len(set(y_true)) > 1:
        generate_roc_curve(y_true, bert_probs, sbert_probs)
    else:
        print("Skipping plot due to insufficient data.")
    print("\nDone.")

import pandas as pd
import sys
import os
from threat_profiler import ThreatProfiler
from tqdm import tqdm

# Configuration
INPUT_FILE = r"e:\Cyber_Threat(abstract)\tweets_final.csv"
OUTPUT_FILE = r"e:\Cyber_Threat(abstract)\tweets_analyzed_finetuned.csv"

def process_csv():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found: {INPUT_FILE}")
        sys.exit(1)

    print(f"Loading data from {INPUT_FILE}...")
    try:
        # Load the dataframe
        df = pd.read_csv(INPUT_FILE)
        print(f"Loaded {len(df)} tweets.")
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    # Ensure 'text' column exists
    if 'text' not in df.columns:
        print("Error: Column 'text' not found in CSV.")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    print("Initializing Threat Profiler...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()

    print("Analyzing tweets (Batch Mode)...")
    
    texts = df['text'].astype(str).tolist()
    
    # 1. Batch Encode
    print(f"encoding {len(texts)} tweets...")
    tweet_embeddings = profiler.model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    
    # 2. Iterate and Search
    results = []
    # 2. Iterate and Search
    results = []
    
    print("Matching threats...")
    import torch
    from sentence_transformers import util
    
    # Pre-calculate TRAM embeddings if not already
    if profiler.tram_embeddings is None:
        profiler.compute_embeddings()
        
    for idx, (text, tweet_emb) in enumerate(zip(texts, tweet_embeddings)):
        # Calculate sim against TRAM
        cos_scores = util.cos_sim(tweet_emb, profiler.tram_embeddings)[0]
        top_results = torch.topk(cos_scores, k=3)
        
        matches = []
        for score, match_idx in zip(top_results.values, top_results.indices):
            if score < 0.75: # Calibrated Threshold (F1 ~0.80)
                continue
            
            match_idx = int(match_idx)
            start_row = profiler.tram_data.iloc[match_idx]
            matches.append({
                'score': float(score),
                'text': start_row['text1'],
                'techniques': start_row['labels']
            })
            
        profile = profiler.generate_profile(matches)
        
        # Original row data
        row_data = df.iloc[idx].to_dict()
        row_data['processed_status'] = profile['status']
        row_data['processed_confidence'] = profile['confidence']
        row_data['processed_techniques'] = str(profile['techniques'])
        row_data['processed_tactics'] = str(profile['tactics'])
        
        results.append(row_data)

    # Save Results
    print(f"Saving results to {OUTPUT_FILE}...")
    output_df = pd.DataFrame(results)
    output_df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    process_csv()

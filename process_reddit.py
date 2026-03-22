import pandas as pd
import sys
import os
from threat_profiler import ThreatProfiler
from tqdm import tqdm
import torch
from sentence_transformers import util

# Configuration
INPUT_FILE = r"e:\Cyber_Threat(abstract)\reddit_security_data.csv"
OUTPUT_FILE = r"e:\Cyber_Threat(abstract)\reddit_analyzed.csv"

def process_reddit():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found: {INPUT_FILE}")
        sys.exit(1)

    print(f"Loading Reddit/Forum data from {INPUT_FILE}...")
    try:
        # Load the dataframe
        df = pd.read_csv(INPUT_FILE)
        # Handle potential NaNs
        df = df.dropna(subset=['text'])
        # Limit to 500 for demo speed if needed, but let's try full batch
        # df = df.head(500) 
        print(f"Loaded {len(df)} posts.")
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    print("Initializing Threat Profiler...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()

    print("Analyzing posts (Batch Mode)...")
    
    texts = df['text'].astype(str).tolist()
    
    # 1. Batch Encode
    print(f"Encoding {len(texts)} posts...")
    # Use smaller batch size for longer texts (forum posts are longer than tweets)
    post_embeddings = profiler.model.encode(texts, batch_size=32, show_progress_bar=True, convert_to_tensor=True)
    
    # 2. Iterate and Search
    results = []
    print("Matching threats...")
    
    # Pre-calculate TRAM embeddings if not already
    if profiler.tram_embeddings is None:
        profiler.compute_embeddings()
        
    for idx, (text, post_emb) in enumerate(zip(texts, post_embeddings)):
        # Calculate sim against TRAM
        cos_scores = util.cos_sim(post_emb, profiler.tram_embeddings)[0]
        top_results = torch.topk(cos_scores, k=3)
        
        matches = []
        for score, match_idx in zip(top_results.values, top_results.indices):
            if score < 0.75: # Slightly lower threshold for forum posts (noisier)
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
    
    # Print Summary
    threat_count = output_df[output_df['processed_status'] != 'Benign'].shape[0]
    print(f"Analysis Complete. Found {threat_count} potential threats out of {len(df)} posts.")

if __name__ == "__main__":
    process_reddit()

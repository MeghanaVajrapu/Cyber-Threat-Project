import pandas as pd
from sklearn.datasets import fetch_20newsgroups
import os
import re

# Configuration
OUTPUT_FILE = r"e:\Cyber_Threat(abstract)\reddit_security_data.csv"

def download_data():
    print("Attempting to download 'sci.crypt' data from sklearn (Reddit-like Forum Data)...")
    try:
        # Fetch the 'sci.crypt' newsgroup data
        # This is high-quality discussion about encryption, security, etc.
        categories = ['sci.crypt']
        newsgroups = fetch_20newsgroups(subset='all', categories=categories, shuffle=True, random_state=42)
        
        print(f"Downloaded {len(newsgroups.data)} posts.")
        
        # Create DataFrame
        df = pd.DataFrame({
            'text': newsgroups.data,
            'source': 'sci.crypt (Reddit Analog)'
        })
        
        # Clean up some headers (From:, Subject:) to make it look more like raw bodies
        def clean_header(text):
            # simplistic check to remove top headers
            lines = text.split('\n')
            # find first blank line
            try:
                idx = lines.index('')
                return '\n'.join(lines[idx+1:])
            except ValueError:
                return text
        
        print("Cleaning headers...")
        df['text'] = df['text'].apply(clean_header)
        
        print(f"Saving to {OUTPUT_FILE}...")
        df.to_csv(OUTPUT_FILE, index=False)
        print("✅ Download Complete!")
        
    except Exception as e:
        print(f"❌ Error downloading: {e}")

if __name__ == "__main__":
    download_data()

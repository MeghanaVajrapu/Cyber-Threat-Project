from threat_profiler import ThreatProfiler

def test():
    print("Initializing Profiler...")
    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()
    
    test_cases = [
        "Attackers used a web shell to persist on the Exchange server.",
        "The weather is sunny and bright today.",
        "Malware encrypts files and demands a ransom payment."
    ]
    
    print("\nRunning Test Cases:")
    for text in test_cases:
        print(f"\nText: {text}")
        matches = profiler.search_threat(text, top_k=3, threshold=0.3)
        profile = profiler.generate_profile(matches)
        print(f"Status: {profile['status']}")
        if profile['status'] != "Benign":
            print(f"Techniques: {profile['techniques']}")
            print(f"Tactics: {profile['tactics']}")

if __name__ == "__main__":
    test()

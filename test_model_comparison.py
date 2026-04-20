import torch  # type: ignore
import pandas as pd  # type: ignore
import json
import ast
import os
import sys
from sentence_transformers import SentenceTransformer, util  # type: ignore
from transformers import BertTokenizer, BertForSequenceClassification  # type: ignore
import torch.nn.functional as F  # type: ignore
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
# Configuration
SBERT_PATH = r"e:\Cyber_Threat(abstract)\fine_tuned_model"
BERT_PATH = r"e:\Cyber_Threat(abstract)\final_bert_model"
TRAM_PATH = r"e:\Cyber_Threat(abstract)\tram_train.tsv"
MITRE_PATH = r"e:\Cyber_Threat(abstract)\enterprise-attack.json"
class ModelComparator:
    def __init__(self):
        print("Loading Refined Models (Hard-Negative Aware)...")
        
        # 1. Load SBERT
        print("Loading SBERT...")
        self.sbert = SentenceTransformer(SBERT_PATH)
        
        # 2. Load BERT (Refined)
        print(f"Loading BERT from {BERT_PATH}...")
        self.bert = BertForSequenceClassification.from_pretrained(BERT_PATH)
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert.eval()
        
        # 3. Load TRAM for Profiling (Technique Identification)
        print("Loading TRAM & MITRE Data for Profiling...")
        self.tram_data = pd.read_csv(TRAM_PATH, sep='\t')
        self.tram_data['labels'] = self.tram_data['labels'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        self.tram_embeddings = self.sbert.encode(self.tram_data['text1'].tolist(), convert_to_tensor=True)
        
        # 4. Load MITRE Map
        self.mitre_map = {}
        self.load_mitre_map()
        
        # 5. Instantiate Profiler (for Keywords)
        from threat_profiler import ThreatProfiler  # type: ignore
        self.profiler = ThreatProfiler()
        print("Initializing Profiler Data (Gazetteer & Mappings)...")
        self.profiler.load_data()
        
        # 6. Load Threat Actor Database for enrichment
        from threat_actor_loader import load_threat_actors, load_malware_db  # type: ignore
        print("Loading Threat Actor Database...")
        self.threat_actor_db = load_threat_actors(MITRE_PATH)
        print("Loading Malware Database...")
        self.malware_db = load_malware_db(MITRE_PATH)
        
    def load_mitre_map(self):
        try:
            with open(MITRE_PATH, 'r', encoding='utf-8') as f:
                mitre_json = json.load(f)
            
            for obj in mitre_json.get('objects', []):
                if obj.get('type') == 'attack-pattern':
                    tech_id = None
                    for ref in obj.get('external_references', []):
                        if ref.get('source_name') == 'mitre-attack':
                            tech_id = ref.get('external_id')
                            break
                    if tech_id:
                        tactics = [phase.get('phase_name') for phase in obj.get('kill_chain_phases', []) if phase.get('kill_chain_name') == 'mitre-attack']
                        if tactics:
                            self.mitre_map[tech_id] = tactics
        except Exception as e:
            print(f"Warning: Could not load MITRE map: {e}")

    def predict_sbert(self, text):
        emb = self.sbert.encode(text, convert_to_tensor=True)
        cos_scores = util.cos_sim(emb, self.tram_embeddings)
        score = torch.max(cos_scores).item()
        return score, "Threat" if score > 0.75 else "Safe", emb

    def predict_bert(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = self.bert(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            score = probs[0][1].item()
        return score, "Threat" if score > 0.5 else "Safe"

    def generate_profile(self, user_text, user_embedding):
        # Find nearest match in TRAM using SBERT embedding
        cos_scores = util.cos_sim(user_embedding, self.tram_embeddings)[0]
        top_results = torch.topk(cos_scores, k=5)
        
        all_techniques = set()
        top_techniques = []  # Track dominant match techniques
        first = True
        for score, idx in zip(top_results.values, top_results.indices):
            row = self.tram_data.iloc[int(idx)]
            for t in row['labels']:
                all_techniques.add(t)
                if first:
                    top_techniques.append(t)
            first = False
        
        all_tactics = set()
        for t_id in all_techniques:
            if t_id in self.mitre_map:
                for tactic in self.mitre_map[t_id]:
                    all_tactics.add(tactic)
        
        # Determine category using dominant technique + keyword boost
        category = self.profiler.determine_category(top_techniques, user_text)
        
        # Build Technique-Tactic Breakdown for UI
        technique_breakdown = []
        for t_id in all_techniques:
            t_tactics = []
            if t_id in self.mitre_map:
                t_tactics = self.mitre_map[t_id]
            
            technique_breakdown.append({
                'id': t_id,
                'tactics': t_tactics
            })

        # NER Extraction (Structured Dict Output)
        extracted_entities = {}
        try:
            from ner_engine import run_ner  # type: ignore
            if hasattr(self.profiler, 'gazetteer') and hasattr(self.profiler, 'ner_pipeline'):
                 extracted_entities = run_ner(user_text, self.profiler.gazetteer, self.profiler.ner_pipeline)
        except ImportError:
            pass
        except Exception as e:
            print(f"NER Error in ModelComparator: {e}")

        # Threat Actor Enrichment
        threat_actor_details = []
        try:
            from threat_actor_loader import enrich_threat_actor, enrich_malware  # type: ignore
            # Check THREAT_ACTOR entities from NER
            actor_names = extracted_entities.get('THREAT_ACTOR', [])
            for actor_name in actor_names:
                info = enrich_threat_actor(actor_name, self.threat_actor_db)
                if info:
                    threat_actor_details.append(info)
            
            # Check MALWARE entities from NER for enrichment
            malware_names = extracted_entities.get('MALWARE', [])
            for malware_name in malware_names:
                info = enrich_malware(malware_name, self.malware_db)
                if info:
                    threat_actor_details.append(info)
        except Exception as e:
            print(f"Enrichment Error: {e}")
                    
        return list(all_techniques), list(all_tactics), category, technique_breakdown, extracted_entities, threat_actor_details

def main():
    comparator = ModelComparator()
    
    print("\n" + "="*70)
    print(" MODEL COMPARISON & THREAT PROFILING TOOL")
    print("="*70)
    print("Type 'exit' to quit.")
    
    while True:
        text = input("\nEnter text to test:\n> ")
        if text.lower() in ['exit', 'quit']:
            break
            
        clean_text = text.strip()
        word_count = len(clean_text.split())
        
        if word_count <= 2:
            print("\n⚠️ Invalid text. Please enter a valid, descriptive sentence instead of single keywords.")
            print("="*70)
            continue
            
        # Predictions
        sbert_score, sbert_label, sbert_emb = comparator.predict_sbert(text)
        bert_score, bert_label = comparator.predict_bert(text)
        
        print("\n" + "-" * 70)
        print(f"{'MODEL':<10} | {'PREDICTION':<10} | {'SCORE':<15}")
        print("-" * 70)
        print(f"{'SBERT':<10} | {sbert_label:<10} | {sbert_score:.4f} (Similarity)")
        print(f"{'BERT':<10} | {bert_label:<10} | {bert_score:.4f} (Probability)")
        print("-" * 70)
        
        # PROFILING (If either model says Threat)
        if sbert_label == "Threat" or bert_label == "Threat":
            print("\n🚨 THREAT DETECTED! Generating Profile (MITRE ATT&CK)...")
            techniques, tactics, category, breakdown, entities, actor_details = comparator.generate_profile(text, sbert_emb)
            
            print(f"Category:   {category}")
            print(f"Techniques: {', '.join(techniques) if techniques else 'Unknown'}")
            print(f"Tactics:    {', '.join(tactics) if tactics else 'Unknown'}")
            if entities:
                print("Entities:")
                for etype, values in entities.items():
                    if values:
                        for v in values:
                            print(f"  - {etype}: {v}")
            if actor_details:
                print("\n🕵️ Threat Actor Intelligence:")
                for actor in actor_details:
                    print(f"  Name:    {actor['name']}")
                    print(f"  Aliases: {', '.join(actor['aliases'][:5])}")
                    print(f"  Info:    {actor['description'][:150]}...")
        else:
            print("\n✅ Status: Safe. No profiling needed.")
            
        print("="*70)

if __name__ == "__main__":
    main()

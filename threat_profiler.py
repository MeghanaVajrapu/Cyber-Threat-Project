import pandas as pd
import json
import ast
import torch
from sentence_transformers import SentenceTransformer, util
from collections import defaultdict
import sys
import os
from transformers import pipeline

# Import NER Engine
try:
    from ner_engine import run_ner, load_gazetteer
except ImportError:
    run_ner = None
    load_gazetteer = None


# ---------------- CONFIGURATION ---------------- #

TRAM_PATH = r"e:\Cyber_Threat(abstract)\tram_train.tsv"
MITRE_PATH = r"e:\Cyber_Threat(abstract)\enterprise-attack.json"
BASE_MODEL_NAME = 'all-MiniLM-L6-v2'
FINE_TUNED_PATH = r"e:\Cyber_Threat(abstract)\fine_tuned_model"
GAZETTEER_PATH = r"e:\Cyber_Threat(abstract)\gazetteer.txt"


# ---------------- THREAT PROFILER CLASS ---------------- #

class ThreatProfiler:
    def __init__(self):

        # 1️⃣ Load SBERT
        if os.path.exists(FINE_TUNED_PATH):
            print(f"Loading Fine-Tuned SBERT model from {FINE_TUNED_PATH}...")
            model_path = FINE_TUNED_PATH
        else:
            print(f"Loading Base SBERT model ({BASE_MODEL_NAME})...")
            model_path = BASE_MODEL_NAME

        self.model = SentenceTransformer(model_path)

        self.tram_data = None
        self.tram_embeddings = None
        self.mitre_map = {}

        # 2️⃣ Load Transformer NER (Optional Enrichment)
        print("Loading Transformer NER Model...")
        try:
            self.ner_pipeline = pipeline(
                "ner",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple"
            )
        except Exception as e:
            print(f"Warning: NER model failed to load: {e}")
            self.ner_pipeline = None

        self.gazetteer = []

        # 3️⃣ Technique-to-Category Mapping (Behavior-Driven)
        self.technique_category_map = {
            "Ransomware": ["T1486", "T1490", "T1491"],
            "Phishing": ["T1566", "T1598", "T1534"],
            "SQL Injection": ["T1190"],
            "Zero-Day Exploit": ["T1203", "T1068", "T1210"],
            "Command and Control": ["T1071", "T1043", "T1573", "T1095"],
            "Data Exfiltration": ["T1041", "T1567", "T1048", "T1537", "T1105"],
            "Credential Access": ["T1003", "T1056", "T1110", "T1555", "T1552"],
            "Persistence": ["T1547", "T1053", "T1136", "T1078"],
            "Lateral Movement": ["T1021", "T1570", "T1550"],
            "Defense Evasion": ["T1027", "T1070", "T1036", "T1562"],
            "Privilege Escalation": ["T1548", "T1134", "T1055"],
            "Discovery": ["T1087", "T1082", "T1083", "T1046"],
            "Malware": ["T1204", "T1059", "T1106"],
        }

        # 4️⃣ Keywords for Secondary Boost Only (NOT primary driver)
        self.keywords = {
            "Ransomware": ["ransom", "encrypt", "bitcoin", "payment", "decrypt", "files locked", "wannacry", "revil", "darkside", "lockbit"],
            "Phishing": ["phishing", "spear phishing", "credential harvest", "credential theft", "fake login", "verify your", "account locked", "urgent action", "suspicious email", "click here"],
            "Keylogger": ["keylog", "keystroke", "logging keys"],
            "Botnet": ["botnet", "ddos", "flood", "c2", "command and control", "zombie", "mirai", "dos attack", "denial of service"],
            "Malware": ["malware", "virus", "trojan", "worm", "infected", "backdoor", "rootkit", "remote access trojan"],
            "SQL Injection": ["sql injection", "sqli", "union select", "drop table", "database dump"],
            "XSS": ["xss", "cross-site scripting", "document.cookie", "reflected xss", "stored xss"],
            "Data Exfiltration": ["exfiltrat", "data breach", "data theft", "data leak", "sensitive data", "stolen data", "exposed records", "dark web"],
            "Zero-Day Exploit": ["zero-day", "0-day", "unpatched", "exploit"],
            "Cryptojacking": ["cryptojacking", "miner", "monero", "mining pool", "coinhive", "crypto miner"],
            "Man-in-the-Middle": ["mitm", "man-in-the-middle", "arp spoofing", "session hijacking"],
            "Social Engineering": ["social engineering", "pretexting", "baiting", "tailgating"],
            "Insider Threat": ["insider threat", "privilege escalation", "unauthorized access", "internal misuse"],
        }


    # ---------------- DATA LOADING ---------------- #

    def load_data(self):

        # Load TRAM
        print("Loading TRAM data...")
        try:
            self.tram_data = pd.read_csv(TRAM_PATH, sep='\t')
            self.tram_data['labels'] = self.tram_data['labels'].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else []
            )
            print(f"Loaded {len(self.tram_data)} TRAM samples.")
        except Exception as e:
            print(f"Error loading TRAM data: {e}")
            sys.exit(1)

        # Load MITRE ATT&CK
        print("Loading MITRE ATT&CK data...")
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
                        tactics = []
                        for phase in obj.get('kill_chain_phases', []):
                            if phase.get('kill_chain_name') == 'mitre-attack':
                                tactics.append(phase.get('phase_name'))

                        if tactics:
                            self.mitre_map[tech_id] = tactics

            print(f"Mapped {len(self.mitre_map)} techniques to tactics.")
        except Exception as e:
            print(f"Error loading MITRE data: {e}")
            sys.exit(1)

        # Load Structured Gazetteer
        print("Loading Gazetteer...")
        if load_gazetteer and os.path.exists(GAZETTEER_PATH):
            try:
                self.gazetteer = load_gazetteer(GAZETTEER_PATH)
                print(f"Loaded {len(self.gazetteer)} structured entities.")
            except Exception as e:
                print(f"Gazetteer load error: {e}")
        else:
            print("Gazetteer not found or load_gazetteer unavailable.")


    # ---------------- EMBEDDINGS ---------------- #

    def compute_embeddings(self):
        print("Computing TRAM embeddings...")
        texts = self.tram_data['text1'].tolist()
        self.tram_embeddings = self.model.encode(
            texts,
            convert_to_tensor=True
        )
        print("Embeddings ready.")


    # ---------------- THREAT SEARCH ---------------- #

    def search_threat(self, user_text, top_k=5, threshold=0.75):

        user_embedding = self.model.encode(user_text, convert_to_tensor=True)
        cos_scores = util.cos_sim(user_embedding, self.tram_embeddings)[0]

        top_results = torch.topk(cos_scores, k=top_k)

        matches = []
        for score, idx in zip(top_results.values, top_results.indices):
            if score < threshold:
                continue

            idx = int(idx)
            row = self.tram_data.iloc[idx]

            matches.append({
                "score": float(score),
                "text": row["text1"],
                "techniques": row["labels"]
            })

        return matches


    # ---------------- CATEGORIZATION (Behavior-Driven) ---------------- #

    def determine_category(self, techniques, user_text=""):
        """
        Weighted scoring categorization:
          1️⃣ Technique-based scoring (primary, weight=5)
          2️⃣ Keyword boost (secondary, weight=3)
          3️⃣ Tactic-based scoring (tertiary, weight=2)
          4️⃣ CVE boost for Zero-Day (weight=4)
        No early returns — all signals contribute before final decision.
        """

        category_scores = defaultdict(int)

        # 1️⃣ Technique-Based Scoring (Primary Driver)
        for t in techniques:
            for category, tech_prefixes in self.technique_category_map.items():
                for prefix in tech_prefixes:
                    if t.startswith(prefix):
                        category_scores[category] += 5  # Strong weight

        # 2️⃣ High-Confidence Exact Keywords (weight=6, beats single technique match)
        # These are unambiguous attack-type names in user text
        high_confidence_keywords = {
            "Ransomware": ["ransomware", "wannacry", "revil", "darkside", "lockbit"],
            "Phishing": ["phishing", "spear phishing", "spearphishing", "verify your", "confirm your identity", "suspicious activity", "account suspended", "unauthorized login", "secure your account", "credentials immediately", "click the link"],
            "Botnet": ["botnet", "ddos", "denial of service"],
            "SQL Injection": ["sql injection", "sqli"],
            "Zero-Day Exploit": ["zero-day", "0-day"],
            "Data Exfiltration": ["exfiltrating", "data exfiltration", "data leak", "data breach"],
            "Credential Access": ["keylog", "credential theft", "steal credentials", "stealing credentials", "password theft", "passwords", "brute force", "credential dump"],
        }
        text = user_text.lower()
        for category, kws in high_confidence_keywords.items():
            if any(k in text for k in kws):
                category_scores[category] += 100  # Massive weight to guarantee override

        # 3️⃣ Keyword Boost (Secondary)
        for category, kws in self.keywords.items():
            matched_count = sum(1 for k in kws if k in text)
            if matched_count > 0:
                category_scores[category] += 3 * min(matched_count, 3)  # Cap at +9

        # 4️⃣ Tactic-Based Scoring (Tertiary)
        tactic_category_map = {
            "impact": ["Ransomware", "Malware"],
            "initial-access": ["Phishing", "SQL Injection", "Zero-Day Exploit"],
            "execution": ["Malware"],
            "exfiltration": ["Data Exfiltration"],
            "credential-access": ["Credential Access"],
            "command-and-control": ["Command and Control", "Botnet"],
            "persistence": ["Persistence", "Malware"],
            "lateral-movement": ["Lateral Movement"],
            "defense-evasion": ["Defense Evasion"],
            "privilege-escalation": ["Privilege Escalation"],
            "discovery": ["Discovery"],
        }

        for t in techniques:
            if t in self.mitre_map:
                for tactic in self.mitre_map[t]:
                    if tactic in tactic_category_map:
                        for cat in tactic_category_map[tactic]:
                            category_scores[cat] += 2

        # 3️⃣ CVE Boost for Zero-Day
        if "cve-" in user_text.lower():
            category_scores["Zero-Day Exploit"] += 4

        if not category_scores:
            return "General Cyber Threat"

        return max(category_scores, key=category_scores.get)


    # ---------------- PROFILE GENERATION ---------------- #

    def generate_profile(self, matches, user_text=""):

        # Run Hybrid NER
        extracted_entities = {}
        if run_ner and user_text:
            extracted_entities = run_ner(
                user_text,
                self.gazetteer,
                self.ner_pipeline
            )

        if not matches:
            return {
                "status": "Benign",
                "confidence": "Low",
                "category": "N/A",
                "techniques": [],
                "tactics": [],
                "entities": extracted_entities
            }

        # --- Use Dominant (Top-Scoring) Technique for Category ---
        top_match = max(matches, key=lambda x: x["score"])
        top_techniques = top_match["techniques"]

        # Determine category from dominant technique + keyword boost
        category = self.determine_category(top_techniques, user_text)

        # Collect all techniques and tactics for full profile
        all_techniques = set()
        for m in matches:
            for t in m["techniques"]:
                all_techniques.add(t)

        all_tactics = set()
        for tech in all_techniques:
            if tech in self.mitre_map:
                all_tactics.update(self.mitre_map[tech])

        avg_score = sum(m["score"] for m in matches) / len(matches)
        confidence = (
            "High" if avg_score > 0.7
            else "Medium" if avg_score > 0.5
            else "Low"
        )

        return {
            "status": "Cyber Threat Detected",
            "confidence": confidence,
            "category": category,
            "techniques": list(all_techniques),
            "tactics": list(all_tactics),
            "details": matches,
            "entities": extracted_entities
        }


# ---------------- MAIN EXECUTION ---------------- #

if __name__ == "__main__":

    if not os.path.exists(TRAM_PATH) or not os.path.exists(MITRE_PATH):
        print("Error: Required data files not found.")
        sys.exit(1)

    profiler = ThreatProfiler()
    profiler.load_data()
    profiler.compute_embeddings()

    print("\n--- Cyber Threat Detection System Ready ---")
    print("Type text to analyze (or 'exit')")

    while True:
        try:
            user_input = input("\nInput> ")

            if user_input.lower() in ["exit", "quit"]:
                break

            if not user_input.strip():
                continue

            matches = profiler.search_threat(
                user_input,
                top_k=5,
                threshold=0.75
            )

            profile = profiler.generate_profile(
                matches,
                user_text=user_input
            )

            print("\n--- Threat Profile ---")
            print(f"Status: {profile['status']}")

            # Print Entities (Structured)
            if profile.get("entities"):
                print("Entities Detected:")
                for entity_type, values in profile["entities"].items():
                    if values:
                        for value in values:
                            print(f"  - {entity_type}: {value}")

            if profile["status"] != "Benign":
                print(f"Confidence: {profile['confidence']}")
                print(f"Category:   {profile['category']}")
                print(f"Techniques: {', '.join(profile['techniques'])}")
                print(f"Tactics:    {', '.join(profile['tactics'])}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
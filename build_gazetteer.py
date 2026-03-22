# build_gazetteer.py

import json

def build_gazetteer():
    try:
        with open("enterprise-attack.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        gazetteer_entries = []

        for obj in data.get("objects", []):
            if obj.get("type") == "malware":
                gazetteer_entries.append(f"MALWARE::{obj['name'].lower()}")

            elif obj.get("type") == "tool":
                gazetteer_entries.append(f"TOOL::{obj['name'].lower()}")

            elif obj.get("type") == "intrusion-set":
                gazetteer_entries.append(f"THREAT_ACTOR::{obj['name'].lower()}")

        with open("gazetteer.txt", "w", encoding="utf-8") as f:
            for entry in gazetteer_entries:
                f.write(entry + "\n")

        print(f"Gazetteer created with {len(gazetteer_entries)} entries.")

    except Exception as e:
        print(f"Error building gazetteer: {e}")

if __name__ == "__main__":
    build_gazetteer()
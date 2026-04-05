"""
Threat Actor Enrichment Module
Extracts threat actor (intrusion-set) data from MITRE ATT&CK enterprise-attack.json
and provides enrichment functions to display aliases and descriptions.
"""

import json
import os
import re

MITRE_PATH = r"e:\Cyber_Threat(abstract)\enterprise-attack.json"


def clean_description(raw_desc):
    """
    Clean MITRE description by removing markdown links and citation tags.
    '[APT29](https://...)' → 'APT29'
    '(Citation: Some Source 2021)' → removed
    """
    if not raw_desc:
        return ""
    
    # Remove markdown links: [text](url) → text
    cleaned = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', raw_desc)
    
    # Remove citation references: (Citation: ...) 
    cleaned = re.sub(r'\(Citation:[^)]*\)', '', cleaned)
    
    # Clean up extra whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    # Truncate to first 2 sentences
    sentences = cleaned.split(". ")
    short_desc = ". ".join(sentences[:2])
    if not short_desc.endswith("."):
        short_desc += "."
    
    return short_desc


def load_threat_actors(json_path=MITRE_PATH):
    """
    Load all intrusion-set objects from the MITRE ATT&CK JSON file.
    
    Returns:
        dict: Keyed by lowercase actor name AND aliases, value is actor info dict.
    """
    threat_actor_db = {}

    if not os.path.exists(json_path):
        print(f"Warning: MITRE ATT&CK file not found at {json_path}")
        return threat_actor_db

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for obj in data.get("objects", []):
            if obj.get("type") == "intrusion-set":
                name = obj.get("name", "")
                aliases = obj.get("aliases", [])
                description = obj.get("description", "")

                # Clean and truncate the description
                short_desc = clean_description(description)

                actor_info = {
                    "name": name,
                    "aliases": [a for a in aliases if a.lower() != name.lower()],
                    "description": short_desc
                }

                # Index by the primary name
                threat_actor_db[name.lower()] = actor_info

                # Also index by each alias for easy lookup
                for alias in aliases:
                    threat_actor_db[alias.lower()] = actor_info

        print(f"Loaded {len(set(id(v) for v in threat_actor_db.values()))} threat actors from MITRE ATT&CK.")

    except Exception as e:
        print(f"Error loading threat actors: {e}")

    return threat_actor_db


def enrich_threat_actor(entity_name, threat_actor_db):
    """
    Look up a detected entity in the threat actor database.
    
    Args:
        entity_name (str): The detected entity (e.g., "apt29", "Cozy Bear")
        threat_actor_db (dict): The loaded threat actor database
    
    Returns:
        dict or None: Actor info if found, None otherwise
    """
    actor = entity_name.lower().strip()

    if actor in threat_actor_db:
        return threat_actor_db[actor]

    # Try partial matching for cases like "APT 29" vs "APT29"
    normalized = actor.replace(" ", "").replace("-", "")
    for key, value in threat_actor_db.items():
        if key.replace(" ", "").replace("-", "") == normalized:
            return value

    return None


def load_malware_db(json_path=MITRE_PATH):
    """
    Load all malware objects from the MITRE ATT&CK JSON file.
    
    Returns:
        dict: Keyed by lowercase malware name AND aliases, value is malware info dict.
    """
    malware_db = {}

    if not os.path.exists(json_path):
        return malware_db

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for obj in data.get("objects", []):
            if obj.get("type") == "malware":
                name = obj.get("name", "")
                aliases = obj.get("aliases", [])
                description = obj.get("description", "")

                short_desc = clean_description(description)

                malware_info = {
                    "name": name,
                    "aliases": [a for a in aliases if a.lower() != name.lower()],
                    "description": short_desc,
                    "entity_type": "MALWARE"
                }

                malware_db[name.lower()] = malware_info

                for alias in aliases:
                    malware_db[alias.lower()] = malware_info

        print(f"Loaded {len(set(id(v) for v in malware_db.values()))} malware entries from MITRE ATT&CK.")

    except Exception as e:
        print(f"Error loading malware DB: {e}")

    return malware_db


def enrich_malware(entity_name, malware_db):
    """
    Look up a detected malware entity in the malware database.
    
    Args:
        entity_name (str): The detected malware name (e.g., "wannacry", "emotet")
        malware_db (dict): The loaded malware database
    
    Returns:
        dict or None: Malware info if found, None otherwise
    """
    name = entity_name.lower().strip()

    if name in malware_db:
        return malware_db[name]

    # Try normalized matching
    normalized = name.replace(" ", "").replace("-", "")
    for key, value in malware_db.items():
        if key.replace(" ", "").replace("-", "") == normalized:
            return value

    return None


if __name__ == "__main__":
    # Test the loader
    db = load_threat_actors()
    mdb = load_malware_db()
    
    test_actors = ["apt29", "Cozy Bear", "apt28", "Fancy Bear", "Lazarus Group", "fin7"]
    print("\n--- Threat Actor Enrichment Test ---")
    for actor in test_actors:
        info = enrich_threat_actor(actor, db)
        if info:
            print(f"\n✅ {actor}:")
            print(f"   Name: {info['name']}")
            print(f"   Aliases: {', '.join(info['aliases'][:5])}")
            print(f"   Description: {info['description'][:100]}...")
        else:
            print(f"\n❌ {actor}: Not found")

    test_malware = ["wannacry", "emotet", "trickbot", "cobalt strike", "lockbit"]
    print("\n--- Malware Enrichment Test ---")
    for m in test_malware:
        info = enrich_malware(m, mdb)
        if info:
            print(f"\n✅ {m}:")
            print(f"   Name: {info['name']}")
            print(f"   Aliases: {', '.join(info['aliases'][:5])}")
            print(f"   Description: {info['description'][:100]}...")
        else:
            print(f"\n❌ {m}: Not found")

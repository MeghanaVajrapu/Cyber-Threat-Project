"""
Hybrid Cybersecurity NER Engine
Combines Rule-Based, Gazetteer, and Transformer extraction.
Returns structured dict output: {entity_type: [values]}
"""

from rule_ner import extract_rules


def load_gazetteer(path):
    """Load typed gazetteer file (TYPE::name format)."""
    # Common English stopwords and tokens that should never be treated as tools/entities
    STOPWORDS = {
        'a', 'an', 'the', 'at', 'in', 'on', 'to', 'and', 'or', 'is', 'it', 'of',
        'for', 'with', 'by', 'from', 'as', 'that', 'this', 'these', 'those',
        'be', 'are', 'was', 'were', 'he', 'she', 'they', 'we', 'you'
    }

    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "::" in line:
                entry_type, name = line.split("::", 1)
                name = name.strip()
                # Ignore trivial/stopword names that would produce spurious matches
                if name.lower() in STOPWORDS:
                    continue
                entries.append((entry_type.strip(), name.lower()))
            else:
                name = line.lower()
                if name in STOPWORDS:
                    continue
                entries.append(("KNOWN_ENTITY", name))

    return entries


def extract_gazetteer(text, gazetteer):
    """Match text against typed gazetteer entries."""
    entities = {}
    text_lower = text.lower()

    import re

    for entry_type, name in gazetteer:
        # Use word-boundary regex to avoid matching substrings (e.g., 'net' inside 'internet')
        try:
            pattern = r"\b" + re.escape(name) + r"\b"
            if re.search(pattern, text_lower):
                if entry_type not in entities:
                    entities[entry_type] = []
                if name not in entities[entry_type]:
                    entities[entry_type].append(name)
        except re.error:
            # Fallback to substring check if regex build fails for unusual names
            if name in text_lower:
                if entry_type not in entities:
                    entities[entry_type] = []
                if name not in entities[entry_type]:
                    entities[entry_type].append(name)

    return entities


def extract_transformer_entities(text, model=None):
    """Extract entities using a Transformer NER model."""
    entities = {}

    if not model:
        return entities

    try:
        results = model(text)
        for ent in results:
            label = ent.get("entity_group") or ent.get("entity", "MISC")
            word = ent.get("word", "").strip()
            score = ent.get("score", 0)
            
            # Filter out junk: subword tokens (##), pure numbers, too short, low confidence
            if (len(word) <= 3 
                or word.startswith("##") 
                or word.replace("#", "").isdigit()
                or all(c in "#" for c in word)
                or score < 0.85):
                continue
                
            if label not in entities:
                entities[label] = []
            if word not in entities[label]:
                entities[label].append(word)
    except Exception as e:
        print(f"NER Model Error: {e}")

    return entities


def run_ner(text, gazetteer, model=None):
    """
    Hybrid Cybersecurity NER — returns structured dict:
      {entity_type: [values]}

    Priority: Rule-based > Gazetteer > Transformer
    """

    final_entities = {}

    # 1️⃣ Rule-Based (CVE, IP, URL, FILE_HASH)
    rule_entities = extract_rules(text)
    for key, values in rule_entities.items():
        if values:
            final_entities[key] = values

    # 2️⃣ Gazetteer-Based (MALWARE, TOOL, THREAT_ACTOR)
    gaz_entities = extract_gazetteer(text, gazetteer)
    for key, values in gaz_entities.items():
        if key not in final_entities:
            final_entities[key] = values
        else:
            for v in values:
                if v not in final_entities[key]:
                    final_entities[key].append(v)

    # 3️⃣ Transformer-Based (ORG, PER, LOC, MISC)
    transformer_entities = extract_transformer_entities(text, model)

    # Build set of known threat actor names from gazetteer for PER validation
    known_actors = set()
    for entry_type, name in gazetteer:
        if entry_type == "THREAT_ACTOR":
            known_actors.add(name.lower())

    seen_words = set()
    for vals in final_entities.values():
        for v in vals:
            seen_words.add(v.lower())

    for key, values in transformer_entities.items():
        for v in values:
            # For PER entities, only keep if matching a known threat actor
            # This prevents regular person names from appearing as threat indicators
            if key == "PER":
                if not any(v.lower() in actor or actor in v.lower() for actor in known_actors):
                    continue

            # Only add if not redundant with rule/gazetteer
            is_redundant = any(
                v.lower() in s or s in v.lower()
                for s in seen_words
            )
            if not is_redundant:
                if key not in final_entities:
                    final_entities[key] = []
                final_entities[key].append(v)
                seen_words.add(v.lower())

    return final_entities

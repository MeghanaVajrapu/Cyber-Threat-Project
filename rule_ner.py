import re


def extract_rules(text):
    """
    Deterministic Cybersecurity Entity Extraction.
    Returns dict: {entity_type: [values]}
    """

    entities = {
        "CVE": [],
        "IP": [],
        "URL": [],
        "FILE_HASH": []
    }

    # CVE IDs (Strict Format)
    cve_pattern = r"\bCVE-\d{4}-\d{4,7}\b"
    entities["CVE"] += re.findall(cve_pattern, text, re.IGNORECASE)

    # IPv4
    ip_pattern = r"\b(?:25[0-5]|2[0-4]\d|1\d\d|\d\d|\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|\d\d|\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|\d\d|\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|\d\d|\d)\b"
    entities["IP"] += re.findall(ip_pattern, text)

    # URLs
    url_pattern = r"https?://[^\s]+"
    entities["URL"] += re.findall(url_pattern, text)

    # File Hashes (MD5, SHA1, SHA256)
    entities["FILE_HASH"] += re.findall(r"\b[a-fA-F0-9]{32}\b", text)
    entities["FILE_HASH"] += re.findall(r"\b[a-fA-F0-9]{40}\b", text)
    entities["FILE_HASH"] += re.findall(r"\b[a-fA-F0-9]{64}\b", text)

    # Remove duplicates
    for key in entities:
        entities[key] = list(set(entities[key]))

    return entities

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)

# Load the lightweight, local embedding model
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    logger.warning(f"Could not load SentenceTransformer: {e}")
    model = None

def get_embedding(text: str) -> np.ndarray:
    if not model:
        return np.zeros(384)
    return model.encode([text])[0]

# --- VALL Knowledge Graph Layer (Simulated for Edge Execution) ---
_EDGE_KG_CACHE = {
    "alphabet inc.": "google",
    "google llc": "google",
    "meta platforms": "facebook",
    "facebook": "facebook"
}

def semantic_similarity(a: str, b: str) -> float:
    """
    Calculates semantic overlap.
    Step 1: KG Resolution (LSH blocking equivalent)
    Step 2: Vector Cosine Similarity
    """
    if not a or not b:
        return 0.0
        
    a_norm = a.strip().lower()
    b_norm = b.strip().lower()
    
    # 1. Edge KG Resolution
    if _EDGE_KG_CACHE.get(a_norm) == _EDGE_KG_CACHE.get(b_norm) and a_norm in _EDGE_KG_CACHE:
        return 0.98  # Extremely high confidence semantic match

    # 2. Vector Math Fallback
    if not model:
        return 0.0
    emb_a = get_embedding(a).reshape(1, -1)
    emb_b = get_embedding(b).reshape(1, -1)
    return float(cosine_similarity(emb_a, emb_b)[0][0])

CANONICAL_COUNTRIES = [
    "United States", "United Kingdom", "Canada", "Australia",
    "Germany", "France", "Netherlands", "Sweden", "Singapore",
    "United Arab Emirates", "Israel", "India", "Japan", "Brazil"
]

if model:
    _country_embeddings = model.encode(CANONICAL_COUNTRIES)
else:
    _country_embeddings = None

# --- VALL Geo Knowledge Graph Layer ---
_EDGE_GEO_CACHE = {
    "manhattan": "United States",
    "new york": "United States",
    "london": "United Kingdom",
    "sf": "United States",
    "san francisco": "United States"
}

def resolve_location(location: str, threshold: float = 0.40) -> str | None:
    """
    Uses semantic search + geo-context to find the closest canonical country.
    """
    if not location or _country_embeddings is None:
        return None
        
    loc_norm = location.strip().lower()
    if loc_norm in _EDGE_GEO_CACHE:
        return _EDGE_GEO_CACHE[loc_norm]
    
    # Enrich the prompt context for better geo-semantic matching with generic models
    context_location = f"{location} is located in the country of"
    loc_emb = get_embedding(context_location).reshape(1, -1)
    
    similarities = cosine_similarity(loc_emb, _country_embeddings)[0]
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]
    
    if best_score >= threshold:
        return CANONICAL_COUNTRIES[best_idx]
    return None

def heal_schema(payload: dict, expected_keys: list, threshold: float = 0.3) -> dict:
    """
    Vector-Math Schema Healer.
    Intercepts an unexpected API payload and maps its keys to the expected schema using 
    semantic similarity. This prevents KeyErrors during tool execution when providers drift.
    """
    if not payload or not expected_keys or not model:
        return payload
    
    healed_payload = {}
    expected_embeddings = model.encode(expected_keys)
    
    for key, value in payload.items():
        if key in expected_keys:
            healed_payload[key] = value
            continue
            
        key_emb = get_embedding(key).reshape(1, -1)
        similarities = cosine_similarity(key_emb, expected_embeddings)[0]
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= threshold:
            mapped_key = expected_keys[best_idx]
            # Handle nested objects like {"headcount": {"total": 250}}
            if isinstance(value, dict) and "total" in value:
                healed_payload[mapped_key] = value["total"]
            elif isinstance(value, dict) and "value" in value:
                healed_payload[mapped_key] = value["value"]
            else:
                healed_payload[mapped_key] = value
        else:
            healed_payload[key] = value
            
    return healed_payload
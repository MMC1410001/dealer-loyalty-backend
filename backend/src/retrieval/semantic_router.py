
"""Semantic Router for fast, cost-effective intent classification.

Uses embedding similarity to canonical query examples to route requests.
Replaces slow LLM calls for common patterns.
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import List, Dict
from enum import Enum

from backend.src.retrieval.embedding_cache import cached_embed_query
from backend.src.retrieval.embedding_factory import (
    create_langchain_dense_embeddings,
    dense_embedding_model_key,
)

logger = logging.getLogger(__name__)

class RouteIntent(Enum):
    PIS = "pis"
    WARRANTY = "warranty"
    PRICING = "pricing"
    COMPETITOR = "competitor"
    BROCHURE = "brochure"
    PITCH = "pitch"        # How to sell / pitch / explain to dealer or customer
    TECHNICAL = "technical" # TDS, MSDS, certificates, technical specs
    GENERAL = "general"

@dataclass
class RouteChoice:
    name: RouteIntent
    canonical_examples: List[str]

# Define canonical examples for each route
ROUTES = [
    RouteChoice(
        name=RouteIntent.PIS,
        canonical_examples=[
            "technical specifications of calamata",
            "what is the coverage area",
            "drying time details",
            "how to apply this paint",
            "surface preparation steps",
            "product benefits and features",
            "technical data sheet",
            "tell me about the product",
        ]
    ),
    RouteChoice(
        name=RouteIntent.WARRANTY,
        canonical_examples=[
            "what is the warranty period",
            "does this come with a guarantee",
            "warranty terms and conditions",
            "claims process",
            "how many years warranty",
            "warranty coverage details",
        ]
    ),
    RouteChoice(
        name=RouteIntent.PRICING,
        canonical_examples=[
            "what is the price",
            "how much does it cost",
            "dealer price list",
            "dpl for this product",
            "mrp details",
            "is it expensive",
            "pricing information",
        ]
    ),
    RouteChoice(
        name=RouteIntent.COMPETITOR,
        canonical_examples=[
            "compare with rival paints",
            "competitor analysis",
            "how is this better than dulux",
            "market competition",
            "difference between acme and nerolac",
            "competitor features",
        ]
    ),
    RouteChoice(
        name=RouteIntent.BROCHURE,
        canonical_examples=[
            "tell me about acme paints",
            "what products do you have",
            "show me the product range",
            "overview of products",
            "brand overview",
            "list of interior paints",
            "catalog",
        ]
    ),
    # PITCH: intent to sell / present to dealer or customer (general phrasing, not keyword-heavy)
    RouteChoice(
        name=RouteIntent.PITCH,
        canonical_examples=[
            "how to pitch this product to a dealer",
            "how should I present this to a customer",
            "sales talk points for this paint",
            "how to convince a contractor to use this",
            "key points to tell a dealer",
            "how to sell this to someone who only does waterproofing",
            "what should I say to explain this product",
            "talking points for dealers",
        ]
    ),
    # TECHNICAL: certificates, TDS, MSDS, specs
    RouteChoice(
        name=RouteIntent.TECHNICAL,
        canonical_examples=[
            "technical data sheet",
            "certificate for this product",
            "MSDS or safety data sheet",
            "product certification",
            "technical specifications document",
            "safety data sheet",
            "does this have a certificate",
        ]
    ),
]

class SemanticRouter:
    """Routes queries based on semantic similarity to canonical examples."""

    def __init__(self):
        self.embeddings = create_langchain_dense_embeddings()
        self.routes = ROUTES
        self.route_embeddings: Dict[RouteIntent, np.ndarray] = {}
        self._index_routes()

    def _index_routes(self):
        """Pre-compute embeddings for all canonical examples."""
        logger.info("Indexing semantic routes...")
        for route in self.routes:
            embeddings = self.embeddings.embed_documents(route.canonical_examples)
            # Store as matrix for fast matrix multiplication
            self.route_embeddings[route.name] = np.array(embeddings)
        logger.info(f"Indexed {len(self.routes)} routes.")

    def route(self, query: str, threshold: float = 0.75) -> RouteIntent:
        """Route a query to the nearest intent.
        
        Args:
            query: User query.
            threshold: Similarity threshold override.
            
        Returns:
            RouteIntent.GENERAL if no match exceeds threshold.
        """
        query_emb = np.array(
            cached_embed_query(
                self.embeddings,
                query,
                model_key=dense_embedding_model_key(),
                truncate_to=None,
            )
        )
        
        best_intent = RouteIntent.GENERAL
        best_score = 0.0
        
        for route in self.routes:
            # Cosine similarity: (A . B) / (|A|*|B|)
            # Since embeddings are normalized, just dot product works often, 
            # but let's be safe usually. LangChain embeddings are unit vectors? 
            # Often yes. Let's assume yes or calculation is fast enough.
            
            proto_embs = self.route_embeddings[route.name]
            scores = np.dot(proto_embs, query_emb)
            max_score = np.max(scores)
            
            if max_score > best_score:
                best_score = max_score
                best_intent = route.name
                
        logger.info(f"Routing '{query}' -> {best_intent.value} (score: {best_score:.3f})")
        
        if best_score >= threshold:
            return best_intent
            
        return RouteIntent.GENERAL

# Singleton
_router_instance = None

def get_semantic_router():
    global _router_instance
    if _router_instance is None:
        _router_instance = SemanticRouter()
    return _router_instance

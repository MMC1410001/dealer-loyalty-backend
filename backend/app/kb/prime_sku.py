"""Compatibility shim: use ``backend.app.kb.prime_product_name`` (I50/E50/D20 are product names, not pack SKUs)."""

from backend.app.kb.prime_product_name import *  # noqa: F403

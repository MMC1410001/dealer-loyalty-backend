"""MongoDB connection manager for conversation storage."""

import logging
import os
import threading

logger = logging.getLogger(__name__)

# MongoDB client singleton
_mongo_client = None
_mongo_db = None
_mongo_lock = threading.Lock()


def get_mongodb():
    """Get or create MongoDB connection."""
    global _mongo_client, _mongo_db

    if _mongo_db is not None:
        return _mongo_db

    with _mongo_lock:
        if _mongo_db is not None:
            return _mongo_db
        try:
            from pymongo import MongoClient
            from pymongo.errors import ConnectionFailure

            mongo_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
            mongo_db_name = os.getenv("MONGODB_DB", "acme_paints")

            _mongo_client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000
            )

            # Test connection
            _mongo_client.admin.command("ping")

            _mongo_db = _mongo_client[mongo_db_name]

            # Create indexes for better performance
            _create_indexes(_mongo_db)

            logger.info("Connected to MongoDB")
            return _mongo_db

        except ImportError:
            logger.error("pymongo not installed. Run: pip install pymongo")
            raise
        except ConnectionFailure as e:
            logger.error("Failed to connect to MongoDB: %s", e)
            raise


def _create_indexes(db):
    """Create indexes for better query performance."""
    # Users collection
    db.users.create_index("username", unique=True)

    # Conversations collection
    db.conversations.create_index("user_id")
    db.conversations.create_index([("updated_at", -1)])
    db.conversations.create_index([("user_id", 1), ("is_active", 1), ("updated_at", -1)])

    # Messages collection
    db.messages.create_index("conversation_id")
    db.messages.create_index([("conversation_id", 1), ("created_at", 1)])
    db.messages.create_index("query_type")
    db.messages.create_index("query_intent")
    db.messages.create_index("detected_product")

    logger.debug("MongoDB indexes created")


def close_mongodb():
    """Close MongoDB connection."""
    global _mongo_client, _mongo_db
    if _mongo_client is not None:
        _mongo_client.close()
        _mongo_client = None
        _mongo_db = None
        logger.info("MongoDB connection closed")

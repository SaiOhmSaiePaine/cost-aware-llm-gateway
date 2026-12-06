"""Async Redis connection pool and HNSW vector index bootstrap."""
import logging

from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.exceptions import RedisError, ResponseError

from src.config import Settings

logger = logging.getLogger(__name__)
_REQUIRED_TAG_FIELDS = ("user_tag", "sys_tag", "route_tag", "model_tag")


def _to_str(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def _attr_to_dict(field_meta: object) -> dict[str, object] | None:
    """Normalize RediSearch FT.INFO attribute metadata from either RESP3 dict or RESP2 flat k/v list."""
    if isinstance(field_meta, dict):
        return {_to_str(k).lower(): v for k, v in field_meta.items()}
    if isinstance(field_meta, (list, tuple)) and len(field_meta) >= 2 and len(field_meta) % 2 == 0:
        return {_to_str(field_meta[i]).lower(): field_meta[i + 1] for i in range(0, len(field_meta), 2)}
    return None


def _index_matches_schema(attrs: object, expected_dim: int) -> bool:
    """Verify all required TAG fields and matching vector DIM exist; fail closed on unexpected shapes."""
    if not isinstance(attrs, (list, tuple)) or not attrs:
        return False
    tag_fields: set[str] = set()
    vector_dim_ok = True
    saw_vector = False
    for raw_meta in attrs:
        meta = _attr_to_dict(raw_meta)
        if not meta:
            continue
        name = _to_str(meta.get("attribute") or meta.get("identifier") or "")
        ftype = _to_str(meta.get("type") or "").upper()
        if name in _REQUIRED_TAG_FIELDS and (not ftype or ftype == "TAG"):
            tag_fields.add(name)
        if name == "vector" or ftype == "VECTOR":
            saw_vector = True
            raw_dim = meta.get("dim")
            if raw_dim is not None:
                try:
                    vector_dim_ok = int(_to_str(raw_dim)) == expected_dim
                except ValueError:
                    vector_dim_ok = False
    return all(req in tag_fields for req in _REQUIRED_TAG_FIELDS) and saw_vector and vector_dim_ok


def create_redis_client(settings: Settings) -> Redis:
    """Create a pooled async client with short timeouts so a dead Redis fails fast."""
    return Redis.from_url(
        settings.redis_url,
        decode_responses=False,  # vectors are raw bytes
        socket_timeout=settings.redis_socket_timeout_seconds,
        socket_connect_timeout=settings.redis_socket_timeout_seconds,
    )


async def ensure_vector_index(client: Redis, settings: Settings) -> bool:
    """Create the HNSW index if missing or stale. Returns False (never raises) if Redis is unavailable."""
    search = client.ft(settings.cache_index_name)
    try:
        info = await search.info()
        attrs = info.get("attributes") if isinstance(info, dict) and "attributes" in info else (
            info.get(b"attributes") if isinstance(info, dict) else None
        )
        if _index_matches_schema(attrs, settings.embedding_dim):
            logger.info("redis_index_exists", extra={"index": settings.cache_index_name})
            return True
        logger.info("redis_index_recreating_for_schema", extra={"index": settings.cache_index_name})
        await search.dropindex(delete_documents=False)
    except ResponseError:
        pass  # Index does not exist yet -> create it below.
    except (RedisError, OSError) as exc:
        logger.warning("redis_unavailable_at_startup", extra={"error": str(exc)})
        return False

    # Only index queried TagFields + HNSW vector; RediSearch still returns unindexed hash fields via RETURN
    # without wasting 256MB Redis RAM on full-text inverted indexes of prompts and answers.
    schema = (
        TagField("user_tag"),
        TagField("sys_tag"),
        TagField("route_tag"),
        TagField("model_tag"),
        VectorField(
            "vector",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": settings.embedding_dim, "DISTANCE_METRIC": "COSINE"},
        ),
    )
    definition = IndexDefinition(prefix=[settings.cache_key_prefix], index_type=IndexType.HASH)
    try:
        await search.create_index(fields=schema, definition=definition)
        logger.info("redis_index_created", extra={"index": settings.cache_index_name})
        return True
    except (RedisError, OSError) as exc:
        logger.warning("redis_index_create_failed", extra={"error": str(exc)})
        return False

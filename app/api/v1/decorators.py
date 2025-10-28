import asyncio
import hashlib
import json
import logging
import time
from typing import Any
from fastapi import HTTPException
from app.core.config import settings
from app.core.auth import get_api_key
from app.services.llm_client import SummarizeResponse
from app.api.v1.endpoints import SummarizeRequest

try:
    from redis.asyncio import Redis as RedisClient  # type: ignore
except Exception:
    RedisClient = None

CACHE_TTL = 300  # seconds default cache ttl
RATE_LIMIT_WINDOW = 60  # seconds window
RATE_LIMIT_MAX = 60     # default max requests per window per api key

# in-memory fallback structures
_inmem_cache: dict = {}
_inmem_cache_lock = asyncio.Lock()
_inmem_rl: dict = {}
_inmem_rl_lock = asyncio.Lock()

logger = logging.getLogger("app.api.v1.decorators")

class Cache:
    @staticmethod
    async def get(key: str):
        if RedisClient:
            try:
                val = await RedisClient.get(key)
                return json.loads(val) if val else None
            except Exception:
                logger.exception("Redis cache GET failed, falling back to memory")
                return await Cache._get_mem(key)
        return await Cache._get_mem(key)

    @staticmethod
    async def set(key: str, value: Any, ttl: int = CACHE_TTL):
        if RedisClient:
            try:
                await RedisClient.set(key, json.dumps(value), ex=ttl)
                return
            except Exception:
                logger.exception("Redis cache SET failed, falling back to memory")
        async with _inmem_cache_lock:
            _inmem_cache[key] = (time.time() + ttl, value)

    @staticmethod
    async def _get_mem(key: str):
        async with _inmem_cache_lock:
            entry = _inmem_cache.get(key)
            if not entry:
                return None
            expires, val = entry
            if time.time() > expires:
                del _inmem_cache[key]
                return None
            return val
        
class RateLimiter:
    @staticmethod
    async def allow(api_key: str, limit: int = RATE_LIMIT_MAX, window: int = RATE_LIMIT_WINDOW) -> bool:
        if not settings.ENABLE_RATE_LIMIT:
            return True
        key = f"rl:{api_key}:{int(time.time() // window)}"
        if RedisClient:
            try:
                cnt = await RedisClient.incr(key)
                if cnt == 1:
                    await RedisClient.expire(key, window)
                return cnt <= limit
            except Exception:
                logger.exception("Redis rate-limit failed, falling back to memory")
                return await RateLimiter._allow_mem(api_key, limit, window)
        return await RateLimiter._allow_mem(api_key, limit, window)

    @staticmethod
    async def _allow_mem(api_key: str, limit: int, window: int) -> bool:
        now = time.time()
        bucket_key = api_key
        async with _inmem_rl_lock:
            window_start, count = _inmem_rl.get(bucket_key, (now, 0))
            if now - window_start >= window:
                _inmem_rl[bucket_key] = (now, 1)
                return True
            if count + 1 > limit:
                _inmem_rl[bucket_key] = (window_start, count)  # keep existing
                return False
            _inmem_rl[bucket_key] = (window_start, count + 1)
            return True

def _make_cache_key(req: SummarizeRequest) -> str:
    payload = {"text": req.text, "lang": req.lang, "max_tokens": req.max_tokens, "tone": req.tone}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"summary:{h}"

def rate_limit(func):
    async def wrapper(*args, **kwargs):
        api_key = kwargs.get('api_key', None) or await get_api_key()
        
        if not await RateLimiter.allow(api_key):
            logger.warning("Rate limit exceeded for api_key=%s", api_key)
            raise HTTPException(status_code=429, detail="rate limit exceeded")

        return await func(*args, **kwargs)
    return wrapper

def cache(func):
    async def wrapper(*args, **kwargs):
        request = kwargs.get('request')
        api_key = kwargs.get('api_key', None) or await get_api_key()

        cache_key = _make_cache_key(request)
        cached = await Cache.get(cache_key)
        if cached:
            logger.info("Cache hit for summary (api_key=%s)", api_key)
            return SummarizeResponse(**cached)

        response = await func(*args, **kwargs)
        await Cache.set(cache_key, response.dict())

        return response
    return wrapper

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader
import os

API_KEY_HEADER = APIKeyHeader(name="Authorization")

def get_api_key(api_key: str = Security(API_KEY_HEADER)):
    if not api_key.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    
    api_key = api_key.split(" ")[1]
    allowed_keys = os.getenv("API_KEYS_ALLOWED", "").split(",")
    
    if api_key not in allowed_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return api_key
# assistant/server.py
import os
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
MODEL = os.getenv("MODEL", "gpt-4o")  # change to whatever is allowed

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set in .env")

app = FastAPI(title="AI Chat Assistant (Simple)")

app.mount("/static", StaticFiles(directory="static"), name="static")

class ChatRequest(BaseModel):
    user_id: str | None = None
    message: str

@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse("static/chat.html")

@app.post("/api/chat")
async def chat(req: ChatRequest):
    # Forward to OpenAI's chat completion endpoint (or other LLM endpoint)
    # Minimal error handling - expand for production
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty message")

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful AI Chat Assistant for the Summer of AI internship."},
            {"role": "user", "content": req.message}
        ],
        "max_tokens": 512,
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(OPENAI_API_URL, headers=headers, json=payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Upstream error: {resp.text}")
        data = resp.json()

    # This structure assumes OpenAI-style response:
    assistant_text = None
    try:
        assistant_text = data["choices"][0]["message"]["content"]
    except Exception:
        assistant_text = data

    return JSONResponse({"reply": assistant_text})

# small health endpoint
@app.get("/api/health")
async def health():
    return {"status":"ok"}

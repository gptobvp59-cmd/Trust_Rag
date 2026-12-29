import json
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from backend.app.config import get_settings
from backend.app.utils.exceptions import TrustRAGError

router = APIRouter(prefix="/api", tags=["Multimodal & Research"])
ws_router = APIRouter(tags=["Multimodal & Research"])


class DeepResearchStartPayload(BaseModel):
    topic: str


@router.post("/multimodal/analyze")
async def analyze_multimodal(
    file: UploadFile = File(...),
    prompt: str = Form("Analyze this file, summarize key points, and extract structured facts."),
    model: Optional[str] = Form(None),
    preferVisionPro: str = Form("false"),
):
    s = get_settings()
    if not s.gemini_api_key.strip():
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is required for multimodal Gemini file, image, video, and audio analysis.",
        )

    raw = await file.read()
    if not raw or len(raw) > s.max_upload_bytes:
        raise HTTPException(status_code=400, detail="Invalid or oversized multimodal file.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="google-genai package is not installed.") from exc

    mime_type = file.content_type or "application/octet-stream"
    target_model = model or s.gemini_model or "gemini-3.5-flash-lite"
    if mime_type.startswith("audio/"):
        target_model = "gemini-3.5-transcribe"
    elif (mime_type.startswith("image/") or mime_type.startswith("video/")) and preferVisionPro.lower() == "true":
        target_model = "gemini-3-pro-image"

    try:
        client = genai.Client(api_key=s.gemini_api_key)
        resp = client.models.generate_content(
            model=target_model,
            contents=[
                types.Part.from_bytes(data=raw, mime_type=mime_type),
                prompt,
            ],
        )
        return {
            "model": target_model,
            "mimeType": mime_type,
            "filename": file.filename or "attachment",
            "analysis": (resp.text or "").strip(),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini multimodal request failed: {exc}") from exc


@router.post("/research/start")
def start_deep_research(payload: DeepResearchStartPayload):
    s = get_settings()
    if not s.gemini_api_key.strip():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is required for Deep Research.")
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Research topic is required.")
    try:
        from google import genai
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="google-genai package is not installed.") from exc

    try:
        client = genai.Client(api_key=s.gemini_api_key)
        interaction = client.interactions.create(
            input=topic,
            agent="deep-research-preview-04-2026",
            background=True,
            agent_config={"type": "deep-research", "thinking_summaries": "auto"},
        )
        return {"interactionId": interaction.id, "status": interaction.status}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Deep Research failed to start: {exc}") from exc


@router.get("/research/{interaction_id}")
def poll_deep_research(interaction_id: str):
    s = get_settings()
    if not s.gemini_api_key.strip():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is required.")
    try:
        from google import genai
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="google-genai package is not installed.") from exc

    try:
        client = genai.Client(api_key=s.gemini_api_key)
        result = client.interactions.get(interaction_id)
        full_output = ""
        thoughts = []
        for step in getattr(result, "steps", []) or []:
            step_type = getattr(step, "type", "")
            if step_type == "model_output":
                for item in getattr(step, "content", []) or []:
                    if getattr(item, "type", "") == "text" and getattr(item, "text", ""):
                        full_output += item.text
            elif step_type == "thought":
                for s_item in getattr(step, "summary", []) or []:
                    if hasattr(s_item, "text") and s_item.text:
                        thoughts.append(s_item.text)
        return {
            "interactionId": result.id,
            "status": result.status,
            "thoughts": thoughts,
            "output": full_output or getattr(result, "output_text", "") or "",
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Deep Research polling failed: {exc}") from exc


@ws_router.websocket("/ws/transcribe")
async def live_transcribe_ws(websocket: WebSocket):
    await websocket.accept()
    s = get_settings()
    if not s.gemini_api_key.strip():
        await websocket.send_text(json.dumps({"error": "GEMINI_API_KEY is required for live audio transcription."}))
        await websocket.close()
        return

    # This route previously acknowledged audio but never transcribed it. Fail explicitly
    # rather than presenting a non-functional placeholder as a live transcription service.
    await websocket.send_text(json.dumps({
        "error": "Live streaming transcription is not implemented in this build. Use /api/multimodal/analyze with an audio file."
    }))
    await websocket.close(code=1003)

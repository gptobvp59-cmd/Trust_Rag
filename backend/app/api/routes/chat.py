import json
import uuid
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.api.routes.queries import persist_pipeline_result
from backend.app.database.database import get_db
from backend.app.database.models import Conversation, Message
from backend.app.dependencies import build_controller, get_llm_provider

router = APIRouter(prefix="/api", tags=["Chat"])


class ConversationCreate(BaseModel):
    title: str = "New Research Session"


class ChatRequest(BaseModel):
    message: str
    conversationId: Optional[str] = None
    mode: str = "trustrag"
    provider: Optional[str] = None
    model: Optional[str] = None
    adaptiveEnabled: bool = True
    useHighThinking: bool = False
    useSearchGrounding: bool = False


@router.get("/conversations")
def list_conversations(db: Session = Depends(get_db)):
    convs = db.query(Conversation).order_by(Conversation.updated_at.desc()).limit(25).all()
    return {
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "created_at": c.created_at.isoformat() if c.created_at else "",
                "updated_at": c.updated_at.isoformat() if c.updated_at else "",
            }
            for c in convs
        ]
    }


@router.post("/conversations", status_code=201)
def create_conversation(payload: ConversationCreate, db: Session = Depends(get_db)):
    cid = str(uuid.uuid4())
    conv = Conversation(id=cid, title=payload.title[:80])
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return {
        "conversation": {
            "id": conv.id,
            "title": conv.title,
            "created_at": conv.created_at.isoformat() if conv.created_at else "",
            "updated_at": conv.updated_at.isoformat() if conv.updated_at else "",
        }
    }


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, db: Session = Depends(get_db)):
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return {
        "conversation": {"id": conv.id, "title": conv.title},
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "model": m.model,
                "provider": m.provider,
                "answer_id": m.answer_id,
                "metadata_json": m.metadata_json,
                "created_at": m.created_at.isoformat() if m.created_at else "",
            }
            for m in msgs
        ],
    }


@router.post("/chat")
def send_chat(payload: ChatRequest, db: Session = Depends(get_db)):
    msg_text = payload.message.strip()
    if not msg_text:
        raise HTTPException(status_code=400, detail="Message is required.")

    conv_id = payload.conversationId or ""
    if not conv_id:
        conv_id = str(uuid.uuid4())
        db.add(Conversation(id=conv_id, title=msg_text[:60]))
        db.commit()
    else:
        conv = db.query(Conversation).filter(Conversation.id == conv_id).first()
        if conv:
            conv.updated_at = datetime.now(timezone.utc)
            db.commit()

    history_rows = (
        db.query(Message)
        .filter(Message.conversation_id == conv_id)
        .order_by(Message.created_at.desc())
        .limit(6)
        .all()
    )
    context_text = "\n".join(f"{m.role}: {m.content}" for m in reversed(history_rows))

    db.add(Message(id=str(uuid.uuid4()), conversation_id=conv_id, role="user", content=msg_text))
    db.commit()

    if payload.mode == "direct_chat":
        try:
            provider = get_llm_provider(payload.provider, db=db)
            prompt = f"Conversation history:\n{context_text}\n\nUser: {msg_text}" if context_text else msg_text
            gen = provider.generate(prompt, "You are a helpful AI research assistant.", model=payload.model)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        db.add(
            Message(
                id=str(uuid.uuid4()),
                conversation_id=conv_id,
                role="assistant",
                content=gen.text,
                model=gen.model,
                provider=gen.provider,
                metadata_json="{}",
            )
        )
        db.commit()
        return {
            "conversationId": conv_id,
            "mode": "direct_chat",
            "finalAnswer": gen.text,
            "provider": gen.provider,
            "model": gen.model,
            "generationMode": getattr(gen, "mode", "LLM"),
            "groundingLinks": [],
        }

    try:
        controller = build_controller(db, provider_name=payload.provider)
        run = controller.run(
            msg_text,
            model=payload.model,
            adaptive=payload.adaptiveEnabled,
            context=context_text,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    persisted = persist_pipeline_result(db, run, model_arg=payload.model)
    db.add(
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conv_id,
            role="assistant",
            content=persisted["finalAnswer"],
            model=persisted["model"],
            provider=persisted["provider"],
            answer_id=persisted["answerId"],
            metadata_json=json.dumps(
                {
                    "status": persisted["status"],
                    "confidence": persisted["confidence"],
                    "citations": persisted["citations"],
                    "groundingLinks": [],
                }
            ),
        )
    )
    db.commit()
    return {"conversationId": conv_id, "mode": "trustrag", **persisted}

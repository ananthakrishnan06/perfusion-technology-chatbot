import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import Boolean, Column, Integer, DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import relationship
from storage.db import Base


def _iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.isoformat() + "Z"
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class User(Base):
    """Represents an authenticated Google user profile."""
    __tablename__ = "users"

    id = Column(String(100), primary_key=True)  # Google 'sub', email hash, or uuid
    email_verified = Column(Boolean, nullable=False, default=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    name = Column(String(255), nullable=False)
    password_hash = Column(String(255), nullable=True)
    given_name = Column(String(100), nullable=True)
    family_name = Column(String(100), nullable=True)
    picture = Column(String(500), nullable=True)
    role = Column(String(100), default="Clinical Perfusionist")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    last_login_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "given_name": self.given_name,
            "family_name": self.family_name,
            "picture": self.picture,
            "role": self.role,
            "created_at": _iso_utc(self.created_at),
            "last_login_at": _iso_utc(self.last_login_at)
        }


class Conversation(Base):
    """Represents a multi-turn chat session with Perfusion AI."""
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(100), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    title = Column(String(255), nullable=False, default="New Perfusion Inquiry")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    # Relationships
    user = relationship("User", backref="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at.asc()"
    )
    memories = relationship(
        "Memory",
        back_populates="conversation",
        cascade="all, delete-orphan"
    )

    def to_dict(self, include_messages: bool = False):
        data = {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "created_at": _iso_utc(self.created_at),
            "updated_at": _iso_utc(self.updated_at),
            "message_count": len(self.messages) if self.messages else 0
        }
        if include_messages and self.messages:
            data["messages"] = [m.to_dict() for m in self.messages]
        return data


class Message(Base):
    """Represents an individual message turn within a conversation."""
    __tablename__ = "messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id = Column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    citations = Column(JSON, nullable=True)     # Stores list of citation dicts
    grounded = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    # Relationships
    conversation = relationship("Conversation", back_populates="messages")

    def to_dict(self):
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "citations": self.citations or [],
            "grounded": self.grounded,
            "created_at": _iso_utc(self.created_at)
        }


class Memory(Base):
    """
    Represents long-term clinical memory extracted across conversations.
    Enables the assistant to recall past clinical discussions, patient cases,
    and user preferences across sessions.
    """
    __tablename__ = "memories"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(100), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    conversation_id = Column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=True,
        index=True
    )
    category = Column(String(50), nullable=False, default="clinical_pearl")  # 'clinical_topic', 'preference', 'case_detail', 'clinical_pearl'
    key = Column(String(100), index=True, nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    # Relationships
    user = relationship("User", backref="memories")
    conversation = relationship("Conversation", back_populates="memories")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "conversation_id": self.conversation_id,
            "category": self.category,
            "key": self.key,
            "content": self.content,
            "created_at": _iso_utc(self.created_at),
            "updated_at": _iso_utc(self.updated_at)
        }


class RevokedToken(Base):
    """
    Stores SHA-256 hashes of revoked session tokens.
    Guarantees session revocation persists across server restarts and multiple instances.
    """
    __tablename__ = "revoked_tokens"

    token_hash = Column(String(64), primary_key=True, index=True)
    revoked_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


class LoginRateLimit(Base):
    """
    Tracks login attempts per IP address across server restarts and multiple instances
    to prevent brute-force attacks.
    """
    __tablename__ = "login_rate_limits"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ip_address = Column(String(45), index=True, nullable=False)
    attempt_time = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True)


class RegisterRateLimit(Base):
    """
    Tracks account registration attempts per IP address across server restarts and multiple instances
    to prevent spam signups and resource exhaustion.
    """
    __tablename__ = "register_rate_limits"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ip_address = Column(String(45), index=True, nullable=False)
    attempt_time = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True)




class AIUsageWindow(Base):
    __tablename__ = "ai_usage_windows"
    bucket = Column(String(64), primary_key=True)
    minute = Column(Integer, primary_key=True, index=True)
    requests = Column(Integer, nullable=False)

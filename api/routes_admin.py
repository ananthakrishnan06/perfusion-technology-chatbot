from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
import csv
import io
import re

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete
from sqlalchemy.orm import Session

from api.pdf_preview import render_document_page
from api.routes_auth import SESSION_MAX_AGE_SECONDS, get_optional_current_user, hash_password, require_admin, verify_password
from storage.admin_state import BOOTSTRAP_ID, audit, invalidate_options_cache, options
from storage.admin_models import AccountControl, AdminSetting, AppSession, AuditEvent, UsageEvent, utcnow
from storage.db import get_db
from storage.db_models import Conversation, Memory, Message, User
from storage.knowledge_archive import (
    DurableStorageError,
    persist_document_durably,
    require_durable_storage,
    tombstone_document_durably,
    update_categories_durably,
)
from config import settings

router = APIRouter(prefix="/admin", tags=["Admin"])
ONLINE_MINUTES = 5


def admin_db(db=Depends(get_db)):
    if db is None:
        raise HTTPException(503, "The dashboard requires a database.")
    return db


def username(user):
    name = user.name.strip()
    return name if "@" not in name else "User " + user.id[-8:]


def stamp(value):
    return value.isoformat() + "Z" if value else None


def protected_user(user):
    return (
        user.id == BOOTSTRAP_ID
        or (user.role or "").lower() in {"admin", "administrator"}
        or user.email.lower() in settings.ADMIN_EMAILS
    )


def session_limit(db):
    return min(options(db).get("session_minutes", SESSION_MAX_AGE_SECONDS // 60), SESSION_MAX_AGE_SECONDS // 60)


def online_sessions(db, now):
    return db.query(AppSession.user_id).filter(
        AppSession.revoked.is_(False),
        AppSession.seen >= now - timedelta(minutes=ONLINE_MINUTES),
        AppSession.started > now - timedelta(minutes=session_limit(db)),
    )


def managed_user(db, user_id):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found.")
    if protected_user(user):
        raise HTTPException(403, "Administrator accounts are protected.")
    return user


@router.get("/page", include_in_schema=False)
async def dashboard_page(request: Request):
    token = request.cookies.get("perfusion_session")
    try:
        profile = await get_optional_current_user(request, "Bearer " + token if token else None)
    except HTTPException as error:
        if error.status_code != 401:
            raise
        profile = None
    if not profile or profile.role != "admin":
        return RedirectResponse(settings.FRONTEND_URL or "/app/", status_code=303)
    page = Path(__file__).resolve().parent / "admin.html"
    return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


class PasswordChange(BaseModel):
    current: str = Field(min_length=1, max_length=1024)
    replacement: str = Field(min_length=12, max_length=1024)

    @field_validator("replacement")
    @classmethod
    def validate_trimmed_length(cls, v: str) -> str:
        if len(v.strip()) < 12:
            raise ValueError("Choose a password with at least 12 non-space characters.")
        return v


@router.post("/password")
def change_password(body: PasswordChange, admin=Depends(require_admin), db: Session = Depends(admin_db)):
    user = db.get(User, admin.sub, with_for_update=True)
    if not user or user.id != BOOTSTRAP_ID or not verify_password(body.current, user.password_hash):
        raise HTTPException(400, "Current password is incorrect.")
    if verify_password(body.replacement, user.password_hash):
        raise HTTPException(400, "Choose a different password.")
    if len(body.replacement.strip()) < 12:
        raise HTTPException(400, "Choose a password with at least 12 non-space characters.")
    user.password_hash = hash_password(body.replacement)
    control = db.get(AccountControl, user.id)
    if not control:
        control = AccountControl(user_id=user.id, status="active")
        db.add(control)
    control.rotate_password = False
    control.revoked_before = utcnow()
    audit(db, admin.sub, "admin_password_changed")
    db.commit()
    response = Response(status_code=204)
    response.delete_cookie("perfusion_session", path="/api/")
    return response


@router.get("/overview")
def overview(admin=Depends(require_admin), db: Session = Depends(admin_db)):
    from api.dependencies import get_document_service
    docs = get_document_service().metadata_store.list_documents()
    now = utcnow()
    query = db.query(UsageEvent)
    last = query.filter(UsageEvent.operation.in_(["chat", "chat_stream", "study"])).order_by(UsageEvent.at.desc()).first()
    return {
        "users": db.query(User).count(),
        "active": online_sessions(db, now).join(User, User.id == AppSession.user_id).distinct().count(),
        "pdfs": len(docs), "indexed": sum(doc.status == "indexed" for doc in docs),
        "requests": query.count(), "today": query.filter(UsageEvent.at >= now.replace(hour=0, minute=0, second=0, microsecond=0)).count(),
        "failed": query.filter_by(success=False).count(), "tokens": None,
        "llm_status": ("Last request succeeded" if last.success else "Last request failed") if last else None,
    }


@router.get("/users")
def users(search: str = "", status: str = "", admin=Depends(require_admin), db: Session = Depends(admin_db)):
    accounts = {row.user_id: row for row in db.query(AccountControl)}
    from sqlalchemy import func
    counts = dict(db.query(UsageEvent.user_id, func.count()).group_by(UsageEvent.user_id))
    seen = dict(db.query(AppSession.user_id, func.max(AppSession.seen)).group_by(AppSession.user_id))
    online = {row[0] for row in online_sessions(db, utcnow())}
    rows = []
    for user in db.query(User).order_by(User.created_at.desc()):
        control = accounts.get(user.id)
        current = control.status if control else "active"
        if current == "active" and control and control.blocked_until and control.blocked_until > utcnow():
            current = "blocked"
        label = username(user)
        if (search and search.casefold() not in label.casefold() and search.casefold() not in user.email.casefold()) or (status and current != status):
            continue
        rows.append({"id": user.id, "username": label, "email": user.email, "status": current, "online": user.id in online and current == "active",
                     "registered": stamp(user.created_at), "last_login": stamp(user.last_login_at), "last_active": stamp(seen.get(user.id)),
                     "requests": counts.get(user.id, 0), "tokens": None, "role": "admin" if protected_user(user) else "user",
                     "daily_limit": control.daily_limit if control else None})
    return rows


class UserAction(BaseModel):
    action: str
    minutes: int = Field(default=60, ge=1, le=10080)
    daily_limit: int | None = Field(default=None, ge=1, le=100000)
    confirmation: str = ""


@router.post("/users/{user_id}")
def change_user(user_id: str, body: UserAction, admin=Depends(require_admin), db: Session = Depends(admin_db)):
    user = managed_user(db, user_id)
    control = db.get(AccountControl, user_id)
    if not control:
        control = AccountControl(user_id=user_id, status="active")
        db.add(control)
    action = body.action
    if action == "suspend":
        control.status = "suspended"
    elif action == "reactivate":
        control.status = "active"
        control.blocked_until = None
    elif action == "block":
        control.blocked_until = utcnow() + timedelta(minutes=body.minutes)
    elif action == "limit":
        control.daily_limit = body.daily_limit
    elif action == "delete":
        if body.confirmation != user_id:
            raise HTTPException(400, "Confirm the user ID to delete this account.")
        control.status = "deleted"
        conversations = db.query(Conversation.id).filter_by(user_id=user_id)
        db.execute(delete(Message).where(Message.conversation_id.in_(conversations)))
        db.execute(delete(Memory).where((Memory.user_id == user_id) | Memory.conversation_id.in_(conversations)))
        db.execute(delete(Conversation).where(Conversation.user_id == user_id))
        db.delete(user)
    elif action != "logout":
        raise HTTPException(400, "Unknown user action.")
    if action in {"logout", "block", "suspend", "delete"}:
        control.revoked_before = utcnow()
        db.query(AppSession).filter_by(user_id=user_id).update({"revoked": True})
    audit(db, admin.sub, "user_" + action, user_id)
    db.commit()
    return {"ok": True}


@router.get("/sessions")
def sessions(admin=Depends(require_admin), db: Session = Depends(admin_db)):
    now = utcnow()
    result = []
    limit = session_limit(db)
    for row, user in db.query(AppSession, User).join(User, User.id == AppSession.user_id).order_by(AppSession.seen.desc()).limit(1000):
        expired = row.started + timedelta(minutes=limit) <= now
        result.append({"id": row.id, "user_id": user.id, "username": username(user), "email": user.email, "browser": row.browser,
                       "login": stamp(row.started), "last_active": stamp(row.seen),
                       "can_sign_out": not protected_user(user) and not row.revoked and not expired,
                       "duration_seconds": max(0, int(((row.seen if row.revoked or expired else now) - row.started).total_seconds())),
                       "status": "revoked" if row.revoked else "expired" if expired else "online" if row.seen >= now-timedelta(minutes=ONLINE_MINUTES) else "offline"})
    return result


@router.delete("/sessions/{session_id}")
def terminate_session(session_id: str, admin=Depends(require_admin), db: Session = Depends(admin_db)):
    row = db.get(AppSession, session_id)
    if not row:
        raise HTTPException(404, "Session not found.")
    managed_user(db, row.user_id)
    row.revoked = True
    audit(db, admin.sub, "session_revoked", row.user_id)
    db.commit()
    return {"ok": True}


@router.post("/sessions/logout-all")
def logout_all(admin=Depends(require_admin), db: Session = Depends(admin_db)):
    for user in db.query(User).all():
        if protected_user(user):
            continue
        row = db.get(AccountControl, user.id)
        if not row:
            row = AccountControl(user_id=user.id, status="active")
            db.add(row)
        row.revoked_before = utcnow()
        db.query(AppSession).filter_by(user_id=user.id).update({"revoked": True})
    audit(db, admin.sub, "normal_sessions_revoked")
    db.commit()
    return {"ok": True}


@router.get("/logs")
def logs(admin=Depends(require_admin), db: Session = Depends(admin_db)):
    return [{"at": stamp(row.at), "actor": row.actor, "action": row.action, "target": row.target}
            for row in db.query(AuditEvent).order_by(AuditEvent.at.desc()).limit(500)]


class SystemSettings(BaseModel):
    max_pdf_mb: int = Field(50, ge=1, le=250)
    daily_requests: int | None = Field(None, ge=1, le=100000)
    max_response_tokens: int | None = Field(None, ge=128, le=16384)
    registrations: bool = True
    maintenance: bool = False
    primary_llm: str = Field("groq", pattern="^(groq|gemini)$")
    retrieval_limit: int = Field(20, ge=1, le=20)
    session_minutes: int = Field(43200, ge=5, le=43200)


@router.get("/settings")
def get_settings(admin=Depends(require_admin), db: Session = Depends(admin_db)):
    default_llm = settings.PRIMARY_LLM_PROVIDER.strip().lower()
    if default_llm not in ("groq", "gemini"):
        default_llm = "groq"
    return SystemSettings(**({"max_pdf_mb": settings.MAX_UPLOAD_SIZE_MB, "session_minutes": 43200, "primary_llm": default_llm} | options(db)))


@router.put("/settings")
def update_settings(body: SystemSettings, admin=Depends(require_admin), db: Session = Depends(admin_db)):
    if body.max_pdf_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(422, f"The server upload ceiling is {settings.MAX_UPLOAD_SIZE_MB} MB.")
    for key, value in body.model_dump().items():
        row = db.get(AdminSetting, key)
        if row:
            row.value = value
        else:
            db.add(AdminSetting(name=key, value=value))
    audit(db, admin.sub, "settings_updated")
    db.commit()
    invalidate_options_cache()
    return body


@router.get("/usage")
def usage(start: str = "", end: str = "", user_id: str = "", export: bool = False,
          admin=Depends(require_admin), db: Session = Depends(admin_db)):
    from datetime import date, datetime, time
    try:
        last = date.fromisoformat(end) if end else utcnow().date()
        first = date.fromisoformat(start) if start else last-timedelta(days=29)
        if not 0 <= (last-first).days <= 366 or last == date.max:
            raise ValueError
    except (ValueError, OverflowError):
        raise HTTPException(400, "Choose a valid date range of up to one year.")
    query = db.query(UsageEvent).filter(UsageEvent.at >= datetime.combine(first, time.min), UsageEvent.at < datetime.combine(last+timedelta(days=1), time.min))
    if user_id:
        query = query.filter_by(user_id=user_id)
    rows = query.order_by(UsageEvent.at, UsageEvent.id).all()
    from api.dependencies import get_document_service
    catalog = get_document_service().metadata_store.list_documents()
    filenames = {doc.document_id: doc.filename for doc in catalog}
    people_query = db.query(User.id, User.name)
    if user_id:
        people_query = people_query.filter(User.id == user_id)
    people = {person.id: username(person) for person in people_query}
    if export:
        file = io.StringIO()
        writer = csv.writer(file)
        writer.writerow(["timestamp", "user_id", "operation", "success", "elapsed_ms", "name", "pdfs"])

        def safe_cell(value):
            if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")):
                return "'" + value
            return value

        for row in rows:
            safe_id = row.user_id or ""
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", safe_id):
                safe_id = ""
            label = people.get(row.user_id, "Removed account" if row.user_id else "Guest")
            titles = ", ".join(filenames.get(document, "Removed PDF") for document in row.documents)
            writer.writerow([stamp(row.at), safe_cell(safe_id), row.operation, row.success, row.elapsed_ms,
                             safe_cell(label), safe_cell(titles)])
        return Response(file.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=usage.csv"})
    daily = Counter(row.at.date().isoformat() for row in rows)
    weekly = Counter((row.at.date()-timedelta(days=row.at.weekday())).isoformat() for row in rows)
    monthly = Counter(row.at.strftime("%Y-%m") for row in rows)
    activity = {}
    by_person = defaultdict(list)
    for row in rows:
        if row.user_id:
            activity.setdefault(row.at.date().isoformat(), set()).add(row.user_id)
        by_person[row.user_id].append(row)

    def totals(events):
        operations = Counter("chat" if event.operation == "chat_stream" else event.operation for event in events)
        return {"total": len(events), "failed": sum(not event.success for event in events),
                "operations": dict(operations), "last_activity": stamp(events[-1].at) if events else None}

    summaries = [{"id": person_id, "name": name, **totals(by_person.get(person_id, []))}
                 for person_id, name in people.items()]
    summaries.sort(key=lambda person: (-person["total"], person["name"].casefold(), person["id"]))
    recent = [{"at": stamp(row.at), "operation": row.operation, "success": row.success, "elapsed_ms": row.elapsed_ms,
               "documents": [filenames.get(document, "Removed PDF") for document in row.documents]}
              for row in reversed(rows[-50:])] if user_id else []
    documents = Counter(document for row in rows for document in row.documents)
    document_titles = Counter()
    subjects = Counter()
    modules = Counter()
    for doc in catalog:
        if documents[doc.document_id]:
            document_titles[doc.filename] += documents[doc.document_id]
        if doc.subject and documents[doc.document_id]:
            subjects[doc.subject] += documents[doc.document_id]
        if doc.module and documents[doc.document_id]:
            modules[doc.module] += documents[doc.document_id]
    return {"start": first.isoformat(), "end": last.isoformat(), "daily": dict(daily), "weekly": dict(weekly), "monthly": dict(monthly),
            "hourly": dict(Counter(row.at.hour for row in rows)),
            "active_users": {day: len(ids) for day, ids in activity.items()},
            "uploads": dict(Counter(doc.uploaded_at[:10] for doc in catalog if first.isoformat() <= doc.uploaded_at[:10] <= last.isoformat())),
            "documents": dict(document_titles), "people": summaries, "recent": recent,
            "guest_requests": len(by_person.get(None, [])),
            "removed_account_requests": sum(len(events) for key, events in by_person.items() if key and key not in people),
            "subjects": dict(subjects), "modules": dict(modules), **totals(rows),
            "average_ms": round(sum(row.elapsed_ms for row in rows)/len(rows)) if rows else None,
            "tokens": None, "estimated_cost": None}
from fastapi import File, Form, UploadFile
from api.dependencies import get_document_service
from ingestion.pdf_loader import PDFLoader, PDFProcessingError
from ingestion.docx_loader import DocxLoader
from ingestion.text_cleaner import TextCleaner
import uuid


class Categories(BaseModel):
    course: str = Field("", max_length=100)
    semester: str = Field("", max_length=100)
    subject: str = Field("", max_length=100)
    module: str = Field("", max_length=100)
    topic: str = Field("", max_length=100)


def _require_document(service, doc_id):
    doc = service.metadata_store.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found.")
    return doc


def _ensure_durable_storage():
    try:
        return require_durable_storage()
    except DurableStorageError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/documents")
def admin_documents(admin=Depends(require_admin), service=Depends(get_document_service)):
    return service.metadata_store.list_documents()


@router.patch("/documents/{doc_id}")
def categorize(doc_id: str, categories: Categories, admin=Depends(require_admin),
               db: Session = Depends(admin_db), service=Depends(get_document_service)):
    _require_document(service, doc_id)
    db.rollback()
    try:
        updated = update_categories_durably(service, doc_id, categories.model_dump(), actor=admin.sub)
    except DurableStorageError as exc:
        raise HTTPException(503, str(exc)) from exc
    if not updated:
        raise HTTPException(404, "Document not found.")
    return {"id": updated.document_id}


def document_path(service, doc_id):
    doc = _require_document(service, doc_id)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", doc_id):
        raise HTTPException(404, "Document not found.")
    path = service.document_path(doc)
    if not path.is_file():
        from storage.knowledge_archive import restore_archived_file
        if not restore_archived_file(service, doc):
            raise HTTPException(404, "The original document is unavailable on this server.")
    return doc, path


@router.get("/documents/{doc_id}/preview")
def preview(doc_id: str, page: int = 1, admin=Depends(require_admin), service=Depends(get_document_service)):
    _, path = document_path(service, doc_id)
    return render_document_page(path, page)


def index_pdf_locally(service, data, name, categories):
    from schemas.document import DocumentMetadata
    import hashlib
    result = service.process_pdf_file(data, name, categories.model_dump())
    audit_action = None
    if result.processing_status == "indexed" and not result.chunk_count:
        message = ("The document has no readable text. Check the file and try again."
                   if name.lower().endswith(".docx") else
                   "The PDF has no extractable text. Enable OCR and reprocess.")
        doc = service.metadata_store.get_document(result.document_id)
        service.metadata_store.delete_document(result.document_id)
        service.metadata_store.add_document(doc.model_copy(update={
            "status": "failed", "error_message": message,
            **categories.model_dump(),
        }), [])
        result.processing_status = "failed"
        result.error_details = message
        audit_action = "pdf_index_failed"
    elif result.processing_status == "indexed":
        audit_action = "pdf_uploaded"
    elif result.processing_status == "failed":
        doc_id = str(uuid.uuid4())
        service.documents_dir.mkdir(parents=True, exist_ok=True)
        (service.documents_dir / (doc_id + service.file_extension(name))).write_bytes(data)
        failed = DocumentMetadata(document_id=doc_id, filename=name, file_hash=hashlib.sha256(data).hexdigest(),
                                  file_size_bytes=len(data), total_pages=result.page_count, total_chunks=0,
                                  status="failed", error_message=result.error_details, **categories.model_dump())
        service.metadata_store.add_document(failed, [])
        result.document_id = doc_id
        audit_action = "pdf_index_failed"
    return result, audit_action


@router.post("/documents/upload")
def upload_documents(files: list[UploadFile] = File(...), categories: str = Form("{}"), replace: str = Form(""),
                admin=Depends(require_admin), db: Session = Depends(admin_db), service=Depends(get_document_service)):
    try:
        tags = Categories.model_validate_json(categories)
    except ValueError:
        raise HTTPException(422, "Invalid document categories.")
    if not 1 <= len(files) <= 10 or (replace and len(files) != 1):
        raise HTTPException(400, "Choose up to ten documents, or one when replacing.")
    if replace:
        _require_document(service, replace)
    limit = min(options(db).get("max_pdf_mb", settings.MAX_UPLOAD_SIZE_MB), settings.MAX_UPLOAD_SIZE_MB)*1024*1024
    # End the read transaction before CPU-heavy extraction and embedding so DB connections do not go stale.
    db.rollback()
    _ensure_durable_storage()
    remaining = limit
    prepared = []
    for file in files:
        raw_name = re.split(r"[/\\]", file.filename or "")[-1][:200]
        name = TextCleaner.sanitize_text(raw_name).strip() or "document"
        data = file.file.read(remaining+1)
        remaining -= len(data)
        if remaining < 0:
            raise HTTPException(413, "The upload exceeds the configured batch limit.")
        try:
            if name.lower().endswith(".docx"):
                DocxLoader.validate_docx_bytes(data, name)
            else:
                PDFLoader.validate_pdf_bytes(data, name)
        except PDFProcessingError:
            audit(db, admin.sub, "pdf_validation_failed")
            db.commit()
            raise HTTPException(422, "Upload a valid PDF or .docx file within the configured limit.")
        prepared.append((data, name))

    results = []
    for data, name in prepared:
        result, audit_action = index_pdf_locally(service, data, name, tags)
        replace_id = replace if (replace and result.processing_status == "indexed" and result.document_id != replace) else None
        if result.processing_status in {"indexed", "failed"}:
            try:
                persist_document_durably(
                    service,
                    result.document_id,
                    data,
                    actor=admin.sub,
                    action=audit_action or "pdf_uploaded",
                    replace_id=replace_id,
                )
            except DurableStorageError as exc:
                service.rollback_document(result.document_id)
                raise HTTPException(503, str(exc)) from exc
            if replace_id:
                service.delete_document(replace_id)
        results.append(result)
    return results


@router.post("/documents/{doc_id}/reprocess")
def reprocess(doc_id: str, admin=Depends(require_admin), db: Session = Depends(admin_db),
              service=Depends(get_document_service)):
    doc, path = document_path(service, doc_id)
    if doc.status != "failed":
        raise HTTPException(409, "Only failed documents can be reprocessed.")
    db.rollback()
    _ensure_durable_storage()
    raw_bytes = path.read_bytes()
    result, _ = index_pdf_locally(service, raw_bytes, doc.filename, Categories(**doc.model_dump()))
    replace_old = doc_id if result.document_id not in {doc_id, "unassigned"} else None
    action = "pdf_reprocessed" if result.processing_status == "indexed" else "pdf_index_failed"
    if result.processing_status in {"indexed", "failed"}:
        try:
            persist_document_durably(
                service,
                result.document_id,
                raw_bytes,
                actor=admin.sub,
                action=action,
                replace_id=replace_old,
            )
        except DurableStorageError as exc:
            if result.document_id != doc_id:
                service.rollback_document(result.document_id)
            raise HTTPException(503, str(exc)) from exc
        if replace_old:
            service.delete_document(replace_old)
    return result


@router.delete("/documents/{doc_id}")
def remove_pdf(doc_id: str, admin=Depends(require_admin), db: Session = Depends(admin_db), service=Depends(get_document_service)):
    _require_document(service, doc_id)
    db.rollback()
    try:
        tombstone_document_durably(doc_id, actor=admin.sub)
    except DurableStorageError as exc:
        raise HTTPException(503, str(exc)) from exc
    service.delete_document(doc_id)
    return {"ok": True}

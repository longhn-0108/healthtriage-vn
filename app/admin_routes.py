import base64
import json
import os
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from app.storage import get_overview_stats, init_db, list_chat_logs, list_users_with_stats
from src.config import (
    BENCHMARK_MODEL_JSON,
    DEFAULT_EMBEDDING_KEY,
    DOCS_PDF_DIR,
    MODELS_DIR,
    TIER3_CHUNKS_JSON,
    VECTORSTORE_DIR,
)

router = APIRouter(prefix="/api/admin", tags=["admin"])

ADMIN_PASSCODE = os.getenv("ADMIN_PASSCODE", "admin123")
_INDEX_LOCK = threading.Lock()
_ADMIN_FAIL_LOG: Dict[str, List[float]] = defaultdict(list)
_MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB


class AdminLoginRequest(BaseModel):
    passcode: str


class AdminDocUpdateRequest(BaseModel):
    passcode: str
    document_title_vi: str
    specialty: str


class AdminDocAddTextRequest(BaseModel):
    passcode: str
    document_title_vi: str
    specialty: str
    content: str


class AdminDocUploadPdfRequest(BaseModel):
    passcode: str
    filename: str
    document_title_vi: str
    specialty: str
    pdf_base64: str


def _require_admin(passcode: str = "", header_passcode: Optional[str] = None) -> None:
    token = (header_passcode or passcode or "").strip()
    if token != ADMIN_PASSCODE:
        raise HTTPException(status_code=401, detail="Yêu cầu đăng nhập quản trị.")


def _append_chunks_incremental(
    doc_id: str,
    filename: str,
    title_vi: str,
    specialty: str,
    raw_text: str,
) -> int:
    """Chia đoạn tài liệu mới, mã hoá bằng model Embedding hiện tại và nối trực tiếp vào FAISS + metadata."""
    import faiss
    import numpy as np
    from app.main import get_pipeline

    pipeline = get_pipeline()
    text_clean = "\n".join(ln.strip() for ln in raw_text.splitlines() if ln.strip())
    if len(text_clean) < 40:
        raise HTTPException(status_code=400, detail="Nội dung tài liệu quá ngắn (cần tối thiểu 40 ký tự).")

    chunk_size, overlap = 750, 100
    pieces = []
    start = 0
    while start < len(text_clean):
        end = min(len(text_clean), start + chunk_size)
        pieces.append(text_clean[start:end].strip())
        if end >= len(text_clean):
            break
        start = max(0, end - overlap)

    base_idx = len(pipeline.retriever.metadata)
    new_records = []
    texts_to_encode = []
    for i, piece in enumerate(pieces, 1):
        ctx_hdr = f"{specialty} | {title_vi} | Phần {i}"
        texts_to_encode.append(f"{ctx_hdr}\n{piece}")
        new_records.append({
            "vector_index": base_idx + i - 1,
            "chunk_id": f"{doc_id}_CH{i:04d}",
            "doc_id": doc_id,
            "filename": filename,
            "document_title_vi": title_vi,
            "specialty": specialty,
            "topic_title": title_vi,
            "section_category": "CLINICAL_GUIDANCE",
            "section_title": f"Nội dung bổ sung — Phần {i}",
            "page_range": str(i),
            "context_header": ctx_hdr,
            "content": piece,
            "prescription_regimen_restricted": False,
            "has_red_flag_signals": False,
            "mentioned_otc_drugs": [],
            "mentioned_etc_drugs": [],
        })

    new_embs = pipeline.retriever.emb_manager.encode_passages(texts_to_encode, show_progress_bar=False)
    new_embs = np.asarray(new_embs, dtype=np.float32)

    with _INDEX_LOCK:
        pipeline.retriever.faiss_index.add(new_embs)
        pipeline.retriever.metadata.extend(new_records)
        store = pipeline.retriever.vector_store
        with open(store.faiss_path, "wb") as _ff:
            _ff.write(faiss.serialize_index(pipeline.retriever.faiss_index).tobytes())
        store.meta_path.write_text(json.dumps(pipeline.retriever.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        store.metadata = pipeline.retriever.metadata
        store.build_and_save_bm25()
        pipeline.retriever.bm25 = store.bm25

    if TIER3_CHUNKS_JSON.exists():
        t3 = json.loads(TIER3_CHUNKS_JSON.read_text(encoding="utf-8"))
        for r in new_records:
            t3.append({
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "filename": r["filename"],
                "document_title_vi": r["document_title_vi"],
                "specialty": r["specialty"],
                "topic_title": r["topic_title"],
                "section_category": r["section_category"],
                "section_title": r["section_title"],
                "page_range": r["page_range"],
                "context_header": r["context_header"],
                "content": r["content"],
                "safety_metadata": {
                    "prescription_regimen_restricted": False,
                    "has_red_flag_signals": False,
                    "mentioned_otc_drugs": [],
                    "mentioned_etc_drugs": [],
                },
            })
        TIER3_CHUNKS_JSON.write_text(json.dumps(t3, ensure_ascii=False, indent=2), encoding="utf-8")

    return len(new_records)


@router.post("/auth")
def api_admin_auth(req: AdminLoginRequest, request: Request):
    client_ip = request.client.host if request.client else "local"
    now = time.time()
    recent_fails = [ts for ts in _ADMIN_FAIL_LOG[client_ip] if now - ts < 300]
    _ADMIN_FAIL_LOG[client_ip] = recent_fails
    if len(recent_fails) >= 10:
        raise HTTPException(status_code=429, detail="Quá nhiều lần nhập sai. Vui lòng thử lại sau 5 phút.")
    if req.passcode == ADMIN_PASSCODE:
        _ADMIN_FAIL_LOG[client_ip].clear()
        return {"authenticated": True}
    _ADMIN_FAIL_LOG[client_ip].append(now)
    raise HTTPException(status_code=401, detail="Mật khẩu quản trị không đúng.")


@router.get("/metrics")
def api_admin_metrics(passcode: str = "", x_admin_passcode: Optional[str] = Header(default=None)):
    from app.main import get_pipeline

    _require_admin(passcode, x_admin_passcode)
    init_db()
    pipeline = get_pipeline()
    golden = []
    if BENCHMARK_MODEL_JSON.exists():
        with open(BENCHMARK_MODEL_JSON, "r", encoding="utf-8") as f:
            golden = json.load(f)
    ft_metrics = {}
    for cand in (
        MODELS_DIR / "embeddings" / DEFAULT_EMBEDDING_KEY / "finetune_metrics_summary.json",
        MODELS_DIR / "embeddings" / "bge_m3_finetuned" / "finetune_metrics_summary.json",
        MODELS_DIR / "embeddings" / "e5_base_finetuned" / "finetune_metrics_summary.json",
    ):
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                ft_metrics = json.load(f)
            break
    return {
        "total_chunks": len(pipeline.retriever.metadata),
        "total_drugs": len(pipeline.query_processor.tier2_monographs),
        "overview_stats": get_overview_stats(),
        "finetune_metrics": ft_metrics,
        "golden_cases": golden,
    }


@router.get("/users")
def api_admin_users(passcode: str = "", q: str = "", limit: int = 100, x_admin_passcode: Optional[str] = Header(default=None)):
    _require_admin(passcode, x_admin_passcode)
    init_db()
    return list_users_with_stats(q=q, limit=limit)


@router.get("/chats")
def api_admin_chats(
    passcode: str = "",
    q: str = "",
    route: str = "ALL",
    feedback: str = "ALL",
    user_id: str = "",
    limit: int = 100,
    x_admin_passcode: Optional[str] = Header(default=None),
):
    _require_admin(passcode, x_admin_passcode)
    init_db()
    return list_chat_logs(q=q, route=route, feedback=feedback, user_id=user_id, limit=limit)


@router.get("/docs")
def api_admin_docs(passcode: str = "", q: str = "", x_admin_passcode: Optional[str] = Header(default=None)):
    from app.main import get_pipeline

    _require_admin(passcode, x_admin_passcode)
    pipeline = get_pipeline()
    q_low = q.strip().lower()
    grouped = {}
    for item in pipeline.retriever.metadata:
        did = item.get("doc_id", "UNKNOWN")
        if did not in grouped:
            grouped[did] = {
                "doc_id": did,
                "document_title_vi": item.get("document_title_vi", ""),
                "specialty": item.get("specialty", ""),
                "filename": item.get("filename", ""),
                "chunk_count": 0,
                "is_custom": did.startswith("DOC_CUSTOM_"),
            }
        grouped[did]["chunk_count"] += 1
    docs = sorted(grouped.values(), key=lambda x: x["doc_id"])
    if q_low:
        docs = [
            d for d in docs
            if q_low in d["doc_id"].lower()
            or q_low in d["document_title_vi"].lower()
            or q_low in d["specialty"].lower()
            or q_low in d["filename"].lower()
        ]
    return docs


@router.put("/docs/{doc_id}")
def api_admin_update_doc(doc_id: str, req: AdminDocUpdateRequest):
    """Sửa tên hiển thị và chuyên khoa của tài liệu y tế đồng bộ trên bộ nhớ và các kho vectorstore."""
    from app.main import get_pipeline

    _require_admin(req.passcode)
    pipeline = get_pipeline()
    new_title = req.document_title_vi.strip()
    new_spec = req.specialty.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Tên tài liệu không được để trống.")

    updated_mem = 0
    for item in pipeline.retriever.metadata:
        if item.get("doc_id") == doc_id:
            item["document_title_vi"] = new_title
            if new_spec:
                item["specialty"] = new_spec
            updated_mem += 1
    if updated_mem == 0:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tài liệu {doc_id}.")

    json_targets = [
        TIER3_CHUNKS_JSON,
        VECTORSTORE_DIR / "e5_base" / "chunks_metadata.json",
        VECTORSTORE_DIR / "e5_base_finetuned" / "chunks_metadata.json",
        VECTORSTORE_DIR / "bge_m3" / "chunks_metadata.json",
        VECTORSTORE_DIR / "bge_m3_finetuned" / "chunks_metadata.json",
    ]
    for p in json_targets:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        changed = False
        for row in data:
            if row.get("doc_id") == doc_id:
                row["document_title_vi"] = new_title
                if new_spec:
                    row["specialty"] = new_spec
                changed = True
        if changed:
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"ok": True, "doc_id": doc_id, "updated_chunks": updated_mem}


@router.post("/docs/add-text")
def api_admin_add_text_doc(req: AdminDocAddTextRequest):
    """Bổ sung tài liệu y tế mới dạng văn bản vào kho tri thức RAG (Incremental Indexing)."""
    _require_admin(req.passcode)
    doc_id = f"DOC_CUSTOM_{int(time.time())}"
    added = _append_chunks_incremental(
        doc_id=doc_id,
        filename=f"{doc_id}.txt",
        title_vi=req.document_title_vi.strip(),
        specialty=req.specialty.strip() or "Đa khoa",
        raw_text=req.content,
    )
    return {"ok": True, "doc_id": doc_id, "added_chunks": added}


@router.post("/docs/upload-pdf")
def api_admin_upload_pdf(req: AdminDocUploadPdfRequest):
    """Tải lên file PDF y tế mới, trích xuất văn bản bằng PyMuPDF và nạp trực tiếp vào FAISS."""
    import pymupdf

    _require_admin(req.passcode)
    safe_fn = os.path.basename(req.filename or "custom_doc.pdf")
    if not safe_fn.lower().endswith(".pdf"):
        safe_fn += ".pdf"
    pdf_bytes = base64.b64decode(req.pdf_base64)
    if len(pdf_bytes) > _MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="File PDF vượt quá giới hạn 20 MB.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File tải lên không đúng định dạng PDF hợp lệ.")
    DOCS_PDF_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DOCS_PDF_DIR / safe_fn
    out_path.write_bytes(pdf_bytes)

    doc = pymupdf.open(str(out_path))
    pages_text = [page.get_text("text") for page in doc]
    doc.close()
    full_text = "\n".join(pages_text)

    doc_id = f"DOC_CUSTOM_{int(time.time())}"
    added = _append_chunks_incremental(
        doc_id=doc_id,
        filename=safe_fn,
        title_vi=req.document_title_vi.strip() or safe_fn,
        specialty=req.specialty.strip() or "Đa khoa",
        raw_text=full_text,
    )
    return {"ok": True, "doc_id": doc_id, "filename": safe_fn, "added_chunks": added}

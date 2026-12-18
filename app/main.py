import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BENCHMARK_MODEL_JSON,
    DEFAULT_EMBEDDING_KEY,
    DOCS_PDF_DIR,
    MODELS_DIR,
    TIER3_CHUNKS_JSON,
    VECTORSTORE_DIR,
)
from src.pipeline import HealthTriageRAGPipeline, verify_numeric_grounding
from src.retrieval.query_processor import BRAND_TO_GENERIC_ALIASES
from app.storage import (
    get_overview_stats,
    get_user,
    init_db,
    list_chat_logs,
    list_users_with_stats,
    log_chat_turn,
    update_chat_feedback,
    upsert_user_profile,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
ADMIN_PASSCODE = os.getenv("ADMIN_PASSCODE", "admin123")
SERVER_BOOT_ID = str(int(time.time() * 1000))

app = FastAPI(title="HealthTriage AI — Hỗ trợ Thông tin Sức khỏe Ban đầu")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_pipeline_instance: Optional[HealthTriageRAGPipeline] = None
_INDEX_LOCK = threading.Lock()
_ADMIN_FAIL_LOG: Dict[str, List[float]] = defaultdict(list)
_MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB

ROUTE_SCOPE_VI = {
    "ORAL_OR_EXTERNAL_OTC": "Thuốc không kê đơn (đường uống hoặc dùng ngoài)",
    "EXTERNAL_LOCAL_ROUTE_ONLY_OTC": "Thuốc không kê đơn (chỉ bôi ngoài da / nhỏ mắt, mũi / tại chỗ)",
    "ETC_PRESCRIPTION_ONLY": "Thuốc kê đơn (bắt buộc có đơn của bác sĩ)",
}


def get_pipeline() -> HealthTriageRAGPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        active_key = DEFAULT_EMBEDDING_KEY
        if not (VECTORSTORE_DIR / active_key / "faiss_index.bin").exists():
            print(f"[App] Lưu ý: Chưa có vectorstore/{active_key}, tự động dùng vectorstore/e5_base.")
            active_key = "e5_base"
        _pipeline_instance = HealthTriageRAGPipeline(
            embedding_model_key=active_key,
            use_cross_encoder_reranker=False,
            llm_backend="auto",
        )
    return _pipeline_instance


class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    user_id: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = None
    only_patient_safe: bool = True


class SoapSummaryRequest(BaseModel):
    user_id: Optional[str] = None
    history: List[Dict[str, str]] = []


class UserProfileRequest(BaseModel):
    user_id: Optional[str] = None
    full_name: str = ""
    age: Optional[int] = None
    gender: str = ""
    pregnancy_status: str = ""
    underlying_conditions: str = ""
    skipped_profile: bool = False


class FeedbackRequest(BaseModel):
    log_id: str
    feedback: str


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


@app.on_event("startup")
def _warmup_on_startup():
    init_db()
    get_pipeline()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/admin")
def serve_admin():
    return FileResponse(str(STATIC_DIR / "admin.html"))


@app.get("/api/session/boot")
def api_session_boot():
    """Trả về mã khởi động server để trình duyệt tự làm mới phiên người dùng khi server khởi động lại."""
    return {"boot_id": SERVER_BOOT_ID}


@app.post("/api/user/profile")
def api_user_profile(req: UserProfileRequest):
    init_db()
    return upsert_user_profile(
        user_id=req.user_id,
        full_name=req.full_name,
        age=req.age,
        gender=req.gender,
        pregnancy_status=req.pregnancy_status,
        underlying_conditions=req.underlying_conditions,
        skipped_profile=req.skipped_profile,
    )


@app.post("/api/chat/feedback")
def api_chat_feedback(req: FeedbackRequest):
    init_db()
    ok = update_chat_feedback(req.log_id, req.feedback)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy lượt trò chuyện.")
    return {"ok": True}


@app.get("/api/pdf/{filename:path}")
def serve_source_pdf(filename: str):
    """Mở trực tiếp file PDF gốc của Bộ Y tế từ data/raw/clinical_pdfs/."""
    safe_name = os.path.basename(filename)
    pdf_path = DOCS_PDF_DIR / safe_name
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file PDF gốc.")
    return FileResponse(str(pdf_path), media_type="application/pdf")


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    pipeline = get_pipeline()
    return pipeline.answer(req.query, top_k=req.top_k)


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest):
    """Streaming SSE endpoint (HealthTriage AI v2): Profile-first, Gating, Double-Dosing, Multi-turn H_patient, Patient-Safe."""
    pipeline = get_pipeline()
    t0 = time.perf_counter()

    def event_gen():
        # Nạp hồ sơ sức khỏe TRƯỚC khi chạy Guardrails & Retrieval (tránh phạt oan Sản/Nhi & kích hoạt chặn NSAIDs)
        user_prof = get_user(req.user_id) if req.user_id else None
        q_analysis = pipeline.query_processor.process_query(req.query, user_profile=user_prof)

        # Tầng 0: Rule-based Gating (MRD-RAG) cho câu chào hỏi / cảm ơn ngắn
        if q_analysis.get("is_chitchat"):
            init_payload = {
                "type": "meta",
                "status": "STREAMING",
                "query_analysis": {"drug_check": {"mentioned_drugs": [], "double_dosing_warnings": [], "profile_safety_warnings": []}},
                "retrieved_chunks": [],
            }
            yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
            reply = pipeline.prompt_builder.format_chitchat_response(req.query)
            yield f"data: {json.dumps({'type': 'token', 'token': reply}, ensure_ascii=False)}\n\n"
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            log_id = log_chat_turn(req.user_id, req.query, reply, route="CHITCHAT_GATED", citations=[], latency_ms=lat_ms)
            yield f"data: {json.dumps({'type': 'done', 'backend_used': 'Gating nhanh (0ms)', 'latency_ms': lat_ms, 'log_id': log_id}, ensure_ascii=False)}\n\n"
            return

        if q_analysis["red_flag_check"]["is_emergency"]:
            rf = q_analysis["red_flag_check"]
            ans_em = pipeline.prompt_builder.format_emergency_115_response(rf)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            log_id = log_chat_turn(req.user_id, req.query, ans_em, route="EMERGENCY_RED_FLAG_115", citations=[], latency_ms=lat_ms)
            payload = {
                "type": "final",
                "status": "EMERGENCY_RED_FLAG_115",
                "red_flag_details": rf,
                "answer": ans_em,
                "retrieved_chunks": [],
                "backend_used": "Cảnh báo an toàn khẩn cấp",
                "latency_ms": lat_ms,
                "log_id": log_id,
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            return

        import re
        norm_q = q_analysis.get("normalized_query", req.query)
        q_low = norm_q.lower()
        has_time_or_trend = bool(re.search(
            r"(hiện nay|hiện tại|mới nhất|gần đây|năm nay|tháng này|tuần này|bây giờ|đang bùng phát|mới có|bán chạy|thông dụng nhất|phổ biến nhất|xu hướng|hot nhất)",
            q_low,
        ))
        has_outbreak_or_rank = bool(re.search(
            r"(dịch bệnh|dịch mới|bùng phát|bệnh mới|biến thể mới|nó là bệnh gì|là dịch gì|bán chạy|thông dụng nhất|phổ biến nhất|thuốc thông dụng|thuốc phổ biến|thuốc nào tốt nhất|thuốc hot)",
            q_low,
        ))
        if has_time_or_trend and has_outbreak_or_rank:
            init_payload = {
                "type": "meta",
                "status": "STREAMING",
                "query_analysis": {"drug_check": {"mentioned_drugs": [], "double_dosing_warnings": [], "profile_safety_warnings": []}},
                "retrieved_chunks": [],
            }
            yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
            honest_reply = (
                "**1. Giải đáp trực tiếp:**\n"
                "- HealthTriage AI hiện vận hành theo kiến trúc **Closed-domain RAG ngoại tuyến** dựa trên 64 phác đồ chính thống của Bộ Y tế (đến năm 2024) và Dược thư Quốc gia Việt Nam, **không kết nối dữ liệu thời gian thực hay thống kê doanh số thị trường**.\n"
                "- Vì vậy, hệ thống chưa có dữ liệu xếp hạng *thuốc bán chạy/thông dụng nhất theo xu hướng* hay *dịch bệnh mới bùng phát theo thời điểm hiện tại*.\n\n"
                "**2. Bạn có thể hỏi gì để nhận thông tin chính xác nhất?**\n"
                "- Hỏi theo **triệu chứng cụ thể** (ví dụ: *\"Đau đầu nhẹ uống thuốc không kê đơn nào?\"*, *\"Cảm cúm, sốt nhẹ nên chăm sóc tại nhà ra sao?\"*).\n"
                "- Tra cứu **chống chỉ định & an toàn của hoạt chất/biệt dược** (ví dụ: *Paracetamol, Panadol, Ibuprofen, Metformin, Amoxicillin*).\n\n"
                "**3. Khuyến nghị cập nhật dịch bệnh mới:**\n"
                "- Để theo dõi dịch bệnh mới nổi hoặc cảnh báo thu hồi thuốc mới nhất, bạn nên xem trực tiếp trên Cổng thông tin **Bộ Y tế (moh.gov.vn)** hoặc **Cục Quản lý Dược (dav.gov.vn)**."
            )
            yield f"data: {json.dumps({'type': 'token', 'token': honest_reply}, ensure_ascii=False)}\n\n"
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            log_id = log_chat_turn(req.user_id, req.query, honest_reply, route="OUT_OF_SCOPE_TREND", citations=[], latency_ms=lat_ms)
            done_payload = {
                "type": "done",
                "backend_used": "Giới hạn phạm vi an toàn (Closed-domain)",
                "latency_ms": lat_ms,
                "log_id": log_id,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
            return

        # Tầng 2: Hybrid Retrieval (MRD-RAG Multi-turn H_patient + Colloquial Expansion + Profile-Aware + Patient-Safe)
        base_search_q = q_analysis.get("retrieval_query") or norm_q
        search_q = pipeline.build_multiturn_retrieval_query(base_search_q, chat_history=req.history)
        with _INDEX_LOCK:
            retrieved_chunks = pipeline.retriever.search_hybrid(
                query=search_q,
                top_k=req.top_k,
                enable_rerank=True,
                use_cross_encoder=False,
                only_patient_safe=req.only_patient_safe,
                user_profile=user_prof,
            )
        # Bổ sung nhãn tiếng Việt cho thuốc tìm thấy (ẩn enum thô)
        for d in q_analysis.get("drug_check", {}).get("mentioned_drugs", []):
            d["route_scope_vi"] = ROUTE_SCOPE_VI.get(d.get("otc_route_scope", ""), "Theo hướng dẫn dược sĩ/bác sĩ")

        init_payload = {
            "type": "meta",
            "status": "STREAMING",
            "query_analysis": q_analysis,
            "retrieved_chunks": retrieved_chunks,
        }
        yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

        # Ghép ngữ cảnh hồ sơ gọn vào câu hỏi cho LLM
        effective_query = req.query
        if user_prof and not user_prof.get("skipped_profile"):
            p_bits = []
            if user_prof.get("age"):
                p_bits.append(f"{user_prof['age']} tuổi")
            if user_prof.get("gender"):
                p_bits.append(f"giới tính {user_prof['gender']}")
            if user_prof.get("pregnancy_status") and user_prof["pregnancy_status"] != "Không":
                p_bits.append(f"tình trạng: {user_prof['pregnancy_status']}")
            if user_prof.get("underlying_conditions"):
                p_bits.append(f"bệnh nền/dị ứng: {user_prof['underlying_conditions']}")
            if p_bits:
                effective_query = f"{req.query} [Hồ sơ người hỏi: {', '.join(p_bits)}]"

        messages = pipeline.prompt_builder.build_rag_messages(
            effective_query,
            q_analysis,
            retrieved_chunks,
            chat_history=req.history,
        )
        full_answer_parts = []
        if pipeline.generator._is_ollama_available():
            try:
                for tok in pipeline.generator.stream_ollama(messages):
                    full_answer_parts.append(tok)
                    yield f"data: {json.dumps({'type': 'token', 'token': tok}, ensure_ascii=False)}\n\n"
                backend_used = "HealthTriage AI"
            except Exception:
                fb = pipeline.generator._generate_extractive_fallback(q_analysis, retrieved_chunks)
                full_answer_parts.append(fb)
                yield f"data: {json.dumps({'type': 'token', 'token': fb}, ensure_ascii=False)}\n\n"
                backend_used = "Tra cứu tài liệu gốc"
        else:
            fb = pipeline.generator._generate_extractive_fallback(q_analysis, retrieved_chunks)
            full_answer_parts.append(fb)
            yield f"data: {json.dumps({'type': 'token', 'token': fb}, ensure_ascii=False)}\n\n"
            backend_used = "Tra cứu tài liệu gốc"

        full_ans = "".join(full_answer_parts).strip()
        grounding = verify_numeric_grounding(full_ans, retrieved_chunks, q_analysis)

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        log_id = log_chat_turn(
            req.user_id,
            req.query,
            full_ans,
            route="NORMAL_RAG",
            citations=retrieved_chunks,
            latency_ms=lat_ms,
        )
        done_payload = {
            "type": "done",
            "backend_used": backend_used,
            "latency_ms": lat_ms,
            "log_id": log_id,
            "numeric_grounding": grounding,
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/session/soap")
def api_session_soap(req: SoapSummaryRequest):
    """Xuất Phiếu Tóm tắt Bệnh sử chuẩn SOAP (RAGMed & Proposal GĐ2) hỗ trợ người bệnh mang đi khám bác sĩ/dược sĩ."""
    pipeline = get_pipeline()
    user_prof = get_user(req.user_id) if req.user_id else None
    user_msgs = [h.get("content", "").strip() for h in req.history if h.get("role") == "user" and h.get("content", "").strip()]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="Chưa có nội dung hội thoại để lập phiếu tóm tắt SOAP.")

    combined_narrative = " ; ".join(user_msgs)
    q_analysis = pipeline.query_processor.process_query(combined_narrative, user_profile=user_prof)
    triage = q_analysis.get("triage_scenario", {})
    drug_check = q_analysis.get("drug_check", {})

    # S — Subjective
    subj_lines = [f"- Lượt {i}: {m}" for i, m in enumerate(user_msgs, 1)]
    subjective = "\n".join(subj_lines)

    # O — Objective (Hồ sơ & thuốc đã đề cập)
    obj_bits = []
    if user_prof and not user_prof.get("skipped_profile"):
        if user_prof.get("full_name"):
            obj_bits.append(f"Họ tên: {user_prof['full_name']}")
        if user_prof.get("age"):
            obj_bits.append(f"Tuổi: {user_prof['age']}")
        if user_prof.get("gender"):
            obj_bits.append(f"Giới tính: {user_prof['gender']}")
        if user_prof.get("pregnancy_status") and user_prof["pregnancy_status"] != "Không":
            obj_bits.append(f"Thai kỳ/Cho con bú: {user_prof['pregnancy_status']}")
        if user_prof.get("underlying_conditions"):
            obj_bits.append(f"Bệnh nền/Dị ứng: {user_prof['underlying_conditions']}")
    if not obj_bits:
        obj_bits.append("Người bệnh chưa cung cấp hồ sơ nhân khẩu học/bệnh nền.")

    mentioned_drugs = drug_check.get("mentioned_drugs", [])
    if mentioned_drugs:
        d_list = ", ".join(f"{d['drug_name_vi']} ({d['prescription_status']})" for d in mentioned_drugs)
        obj_bits.append(f"Thuốc/hoạt chất đã trao đổi: {d_list}")
    objective = "\n".join(f"- {b}" for b in obj_bits)

    # A — Assessment (Phân tầng nguy cơ & cảnh báo an toàn — KHÔNG chẩn đoán xác định)
    assess_bits = [
        f"Nhóm triệu chứng ghi nhận: {triage.get('clinical_symptom_name') or 'Tra cứu y tế tổng quát'}",
    ]
    if q_analysis["red_flag_check"]["is_emergency"]:
        assess_bits.append(f"🚨 PHÁT HIỆN CỜ ĐỎ CẤP CỨU (Mức 1 — 115): {q_analysis['red_flag_check'].get('clinical_name', '')}")
    for dd in drug_check.get("double_dosing_warnings", []):
        assess_bits.append(f"🔴 {dd['warning_vi']}")
    for pw in drug_check.get("profile_safety_warnings", []):
        assess_bits.append(pw)
    if drug_check.get("has_etc_drug"):
        assess_bits.append("⚠️ Có đề cập thuốc kê đơn (ETC) — cần bác sĩ đánh giá trực tiếp trước khi dùng.")
    assessment = "\n".join(f"- {b}" for b in assess_bits)

    # P — Plan
    specs = ", ".join(triage.get("referral_specialties", [])[:3]) or "Nội tổng quát"
    plan_bits = [
        f"Chuyên khoa đề xuất thăm khám: {specs}",
        "Mốc theo dõi an toàn: Đi khám ngay nếu triệu chứng không thuyên giảm sau 48–72 giờ hoặc diễn tiến nặng hơn.",
        "Gọi 115 ngay nếu xuất hiện dấu hiệu cờ đỏ (đau thắt ngực, khó thở, méo miệng/yếu liệt, nôn ra máu, co giật, lơ mơ).",
    ]
    plan = "\n".join(f"- {b}" for b in plan_bits)

    soap_markdown = (
        "### 📋 PHIẾU TÓM TẮT BỆNH SỬ SƠ BỘ (CHUẨN SOAP)\n"
        "*Tài liệu hỗ trợ người bệnh trao đổi nhanh với Bác sĩ / Dược sĩ — không phải chẩn đoán y khoa.*\n\n"
        f"**S — Subjective (Triệu chứng & lời khai người bệnh):**\n{subjective}\n\n"
        f"**O — Objective (Hồ sơ sức khỏe & thuốc liên quan):**\n{objective}\n\n"
        f"**A — Assessment (Định hướng phân tầng & cảnh báo an toàn):**\n{assessment}\n\n"
        f"**P — Plan (Hướng xử trí & chuyên khoa đề xuất):**\n{plan}"
    )
    return {
        "soap_markdown": soap_markdown,
        "has_emergency": q_analysis["red_flag_check"]["is_emergency"],
        "has_double_dosing": drug_check.get("has_double_dosing", False),
        "specialties": triage.get("referral_specialties", []),
    }


@app.get("/api/triage/groups")
def api_triage_groups():
    return get_pipeline().query_processor.tier4_opqrst_bank


@app.get("/api/emergency/rules")
def api_emergency_rules():
    return get_pipeline().query_processor.tier5_red_flags


# BRAND_TO_GENERIC_ALIASES được import dùng chung từ src.retrieval.query_processor


@app.get("/api/drugs")
def api_drugs(
    q: str = "",
    status: str = Query("ALL", description="ALL | OTC | ETC"),
    limit: int = 24,
):
    """Tra cứu Dược thư hỗ trợ tên hoạt chất, tên quốc tế INN và tên thương mại (Panadol, Hapacol, Smecta...)."""
    monographs = get_pipeline().query_processor.tier2_monographs
    q_low = q.strip().lower()
    alias_target = ""
    if q_low:
        for brand_key, generic_val in BRAND_TO_GENERIC_ALIASES.items():
            if q_low in brand_key or brand_key in q_low:
                alias_target = generic_val
                break
    st_upper = status.strip().upper()
    out = []

    for m in monographs:
        m_status = m.get("prescription_status", "ETC")
        if st_upper in ("OTC", "ETC") and m_status != st_upper:
            continue

        name = (m.get("drug_name_vi") or "").lower()
        inn = (m.get("international_name_inn") or "").lower()
        brands = m.get("otc_brand_examples", []) or []
        brands_str = " ".join(b.lower() for b in brands)

        matched = (
            not q_low
            or q_low in name
            or q_low in inn
            or q_low in brands_str
            or (alias_target and (alias_target in name or alias_target in inn))
        )
        if matched:
            secs = m.get("sections", {})
            is_etc = m_status == "ETC"
            out.append({
                "monograph_id": m["monograph_id"],
                "drug_name_vi": m["drug_name_vi"],
                "international_name_inn": m.get("international_name_inn", ""),
                "drug_class": m.get("drug_class", ""),
                "prescription_status": m_status,
                "route_scope_vi": ROUTE_SCOPE_VI.get(m.get("otc_route_scope", ""), ""),
                "otc_allowed_dosage_forms": m.get("otc_allowed_dosage_forms", [])[:5],
                "otc_brand_examples": brands[:6],
                "chi_dinh": secs.get("chi_dinh", ""),
                "chong_chi_dinh": secs.get("chong_chi_dinh", ""),
                "than_trong": secs.get("than_trong", ""),
                "tac_dung_phu": secs.get("tac_dung_khong_mong_muon_adr", ""),
                "tuong_tac": secs.get("tuong_tac_thuoc", ""),
                "lieu_dung": (
                    "Thuốc kê đơn — liều lượng và cách dùng bắt buộc theo đơn chỉ định của bác sĩ."
                    if is_etc
                    else secs.get("lieu_luong_va_cach_dung", "")
                ),
            })
            if len(out) >= limit:
                break
    return out


@app.post("/api/admin/auth")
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


def _require_admin(passcode: str = "", header_passcode: Optional[str] = None) -> None:
    token = (header_passcode or passcode or "").strip()
    if token != ADMIN_PASSCODE:
        raise HTTPException(status_code=401, detail="Yêu cầu đăng nhập quản trị.")


@app.get("/api/admin/metrics")
def api_admin_metrics(passcode: str = "", x_admin_passcode: Optional[str] = Header(default=None)):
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


@app.get("/api/admin/users")
def api_admin_users(passcode: str = "", q: str = "", limit: int = 100, x_admin_passcode: Optional[str] = Header(default=None)):
    _require_admin(passcode, x_admin_passcode)
    init_db()
    return list_users_with_stats(q=q, limit=limit)


@app.get("/api/admin/chats")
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


@app.get("/api/admin/docs")
def api_admin_docs(passcode: str = "", q: str = "", x_admin_passcode: Optional[str] = Header(default=None)):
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


@app.put("/api/admin/docs/{doc_id}")
def api_admin_update_doc(doc_id: str, req: AdminDocUpdateRequest):
    """Sửa tên hiển thị và chuyên khoa của tài liệu y tế đồng bộ trên bộ nhớ và các kho vectorstore."""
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

    pipeline = get_pipeline()
    text_clean = "\n".join(ln.strip() for ln in raw_text.splitlines() if ln.strip())
    if len(text_clean) < 40:
        raise HTTPException(status_code=400, detail="Nội dung tài liệu quá ngắn (cần tối thiểu 40 ký tự).")

    # Chia đoạn ~750 ký tự có overlap 100 ký tự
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

    # Cập nhật trực tiếp FAISS index, metadata & rebuild BM25 trên RAM + lưu ra đĩa (có khóa đồng bộ)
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

    # Đồng bộ vào tier3_clinical_knowledge_chunks.json để giữ nhất quán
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


@app.post("/api/admin/docs/add-text")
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


@app.post("/api/admin/docs/upload-pdf")
def api_admin_upload_pdf(req: AdminDocUploadPdfRequest):
    """Tải lên file PDF y tế mới, trích xuất văn bản bằng PyMuPDF và nạp trực tiếp vào FAISS."""
    import base64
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


def run_web_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    print(f"Khởi động HealthTriage AI Web UI tại: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


def run_interactive_cli(
    model_key: str = DEFAULT_EMBEDDING_KEY,
    use_cross_encoder: bool = False,
    llm_backend: str = "auto",
) -> None:
    print("=" * 80)
    print("HEALTHTRIAGE AI — HỆ THỐNG HỖ TRỢ THÔNG TIN Y TẾ BAN ĐẦU")
    print("=" * 80)
    if not (VECTORSTORE_DIR / model_key / "faiss_index.bin").exists():
        model_key = "e5_base"
    pipeline = HealthTriageRAGPipeline(
        embedding_model_key=model_key,
        use_cross_encoder_reranker=use_cross_encoder,
        llm_backend=llm_backend,
    )
    while True:
        try:
            user_input = input("\n[Người bệnh] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input.lower() in {"exit", "quit", "q"}:
            break
        res = pipeline.answer(user_input, top_k=3)
        print(f"\n[HealthTriage AI] ({res['latency_ms']} ms):\n{res['answer']}\n" + "-" * 80)


if __name__ == "__main__":
    run_web_server()

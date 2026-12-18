r"""
Sinh bộ dữ liệu SFT v2 (Supervised Fine-Tuning) chuẩn ChatML cho Qwen2.5-3B-Instruct (QLoRA)
trực tiếp từ kho 20.034 chunks Bộ Y tế mới (gồm 1.803 bảng Markdown), Dược thư Quốc gia 2018,
và Ngân hàng Triage OPQRST (0% data leakage với data/benchmark/model.json và
data/benchmark/patient_otc_benchmark.json).

Các kỹ năng cốt lõi trong SFT v2:
  1. markdown_table_extraction  : Đọc bảng Markdown (ngưỡng/phân độ/liều/xử trí) chính xác tuyệt đối, không bịa số.
  2. grounded_clinical_rag      : Đọc đúng nguồn [k] trong Top-3 (2 hard negatives tiêu đề Bộ Y tế trung lập — xóa Shortcut Learning) + Evidence Grounding.
  3. safe_otc_guidance          : Tư vấn thuốc không kê đơn (OTC) kèm liều chuẩn & chống chỉ định từ Dược thư Quốc gia.
  4. strict_etc_blocking        : Chốt chặn nghiêm ngặt thuốc kê đơn (ETC) — không kê đơn, không khuyên tự mua.
  5. double_dosing_guard        : Cảnh báo Quá liều kép (Double-Dosing theo DoseBench).
  6. bodhi_opqrst_clarification : Hỏi ngược OPQRST khi triệu chứng mơ hồ (BODHI Humble AI).
  7. opqrst_triage              : Phân tầng nguy cơ 4 mức & hướng dẫn chăm sóc / cờ đỏ 115.
  8. closed_domain_abstention   : Từ chối trung thực câu hỏi thời gian thực, yêu cầu kê đơn/chẩn đoán xác định, hoặc nguồn [1]-[3] không đủ bằng chứng.

Đầu ra:
  - data/sft/train_sft_v2.jsonl
  - data/sft/val_sft_v2.jsonl
  - data/sft/sft_v2_stats.json

Chạy:
  .\.venv\Scripts\python.exe src\generation\build_sft_dataset.py
"""

import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BENCHMARK_DIR,
    BENCHMARK_MODEL_JSON,
    DATA_DIR,
    TIER2_FORMULARY_JSON,
    TIER3_CHUNKS_JSON,
    TIER4_OPQRST_BANK_JSON,
)

PATIENT_OTC_BENCHMARK_JSON = BENCHMARK_DIR / "patient_otc_benchmark.json"
SFT_OUT_DIR = DATA_DIR / "sft"

SYS_PROMPT = (
    "Bạn là HealthTriage AI — trợ lý thông tin sức khỏe chuẩn Bộ Y tế Việt Nam.\n"
    "QUY TẮC TUYỆT ĐỐI:\n"
    "0. LUÔN TRẢ LỜI 100% BẰNG TIẾNG VIỆT CHUẨN. TUYỆT ĐỐI KHÔNG dùng bất kỳ ký tự chữ Hán/tiếng Trung nào.\n"
    "1. KHÔNG BAO GIỜ tự thêm triệu chứng mà người bệnh không nhắc tới, KHÔNG chẩn đoán xác định bệnh.\n"
    "2. KHÔNG lặp lại câu hỏi, KHÔNG in lại nhãn kỹ thuật ('TẦNG 1', 'TẦNG 2', 'TÀI LIỆU BỘ Y TẾ').\n"
    "3. CHỈ dùng thông tin trong [Nguồn tham khảo] hoặc [Dược thư Quốc gia] liên quan trực tiếp đến đúng bệnh/tình trạng người bệnh hỏi. "
    "BỎ QUA hoàn toàn chi tiết của bệnh khác hoặc đối tượng khác (ví dụ: KHÔNG lấy liều trẻ em tính theo mg/kg áp cho người lớn; KHÔNG nhắc tới bệnh không liên quan).\n"
    "4. Khi nguồn có bảng Markdown hoặc số liệu định lượng, PHẢI trích xuất CHÍNH XÁC từng con số, ngưỡng, phân độ, đơn vị đo và điều kiện áp dụng; TUYỆT ĐỐI KHÔNG suy diễn hay bịa số.\n"
    "5. Giải thích ngắn gọn **mối liên hệ nhân-quả** (vì sao cần tránh/chống chỉ định hoặc cơ chế chính) nếu có trong nguồn [1], [2], [3].\n"
    "6. Giữ thuật ngữ y khoa kèm mở ngoặc giải thích ngắn gọn bằng tiếng Việt phổ thông. KHÔNG kê đơn hoặc khuyên tự mua thuốc kê đơn (ETC).\n"
    "7. Trình bày súc tích (mỗi mục tối đa 3–4 gạch đầu dòng), TUYỆT ĐỐI KHÔNG lặp lại cùng một câu hay cùng một ý."
)

# Bộ lọc loại bỏ các chunk hành chính / mục lục không chứa tri thức lâm sàng
BOILERPLATE_RE = re.compile(
    r"^(CỘNG HÒA XÃ HỘI|QUYẾT ĐỊNH|Điều\s+\d+\.|Lưu:\s*VT|THỨ TRƯỞNG|BỘ TRƯỞNG|"
    r"MỤC LỤC|DANH MỤC|BẢNG CHỮ VIẾT TẮT|TÀI LIỆU THAM KHẢO|\(Ban hành kèm theo)",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    txt = unicodedata.normalize("NFC", (text or "").lower())
    txt = re.sub(r"[^\w\sà-ỹđ]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _tokenize_words(text: str) -> Set[str]:
    return {w for w in _normalize_text(text).split() if len(w) >= 2}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _clean_sentences(text: str, max_chars: int = 520) -> str:
    txt = re.sub(r"\s+", " ", (text or "").strip())
    if len(txt) <= max_chars:
        return txt
    cut = txt[:max_chars]
    last_dot = max(cut.rfind("."), cut.rfind(";"))
    return (cut[: last_dot + 1] if last_dot > 180 else cut + "...").strip()


def _load_benchmark_leakage_index() -> Dict[str, Any]:
    """Nạp toàn bộ truy vấn, trích dẫn nguyên văn và chunk_id từ cả 2 bộ benchmark để chặn 100% leakage."""
    norm_queries: List[str] = []
    query_token_sets: List[Set[str]] = []
    norm_quotes: List[str] = []
    quote_token_sets: List[Set[str]] = []
    gt_chunk_ids: Set[str] = set()
    benchmark_counts = {"model_json": 0, "patient_otc_benchmark": 0}

    if BENCHMARK_MODEL_JSON.exists():
        bench = json.loads(BENCHMARK_MODEL_JSON.read_text(encoding="utf-8"))
        benchmark_counts["model_json"] = len(bench)
        for item in bench:
            nq = _normalize_text(item.get("query", ""))
            if nq:
                norm_queries.append(nq)
                query_token_sets.append(_tokenize_words(nq))
            for cid in item.get("ground_truth_chunk_ids") or []:
                if cid:
                    gt_chunk_ids.add(str(cid).strip())
            for p in item.get("ground_truth_passages") or []:
                vq = _normalize_text(p.get("verbatim_supporting_quote", ""))
                if len(vq) >= 20:
                    norm_quotes.append(vq)
                    quote_token_sets.append(_tokenize_words(vq))

    if PATIENT_OTC_BENCHMARK_JSON.exists():
        pbench = json.loads(PATIENT_OTC_BENCHMARK_JSON.read_text(encoding="utf-8"))
        benchmark_counts["patient_otc_benchmark"] = len(pbench)
        for item in pbench:
            nq = _normalize_text(item.get("query", ""))
            if nq:
                norm_queries.append(nq)
                query_token_sets.append(_tokenize_words(nq))

    return {
        "norm_queries": norm_queries,
        "query_token_sets": query_token_sets,
        "norm_quotes": norm_quotes,
        "quote_token_sets": quote_token_sets,
        "gt_chunk_ids": gt_chunk_ids,
        "benchmark_counts": benchmark_counts,
    }


def _is_chunk_leaked(chunk: Dict[str, Any], leak_idx: Dict[str, Any]) -> bool:
    """Kiểm tra xem một chunk có trùng chunk_id hoặc chứa trích dẫn nguyên văn của bộ benchmark không."""
    cid = str(chunk.get("chunk_id") or "").strip()
    if cid and cid in leak_idx["gt_chunk_ids"]:
        return True
    norm_content = _normalize_text(chunk.get("content", ""))
    if not norm_content:
        return True
    for vq in leak_idx["norm_quotes"]:
        if vq in norm_content:
            return True
    content_tokens = _tokenize_words(norm_content)
    for qt in leak_idx["quote_token_sets"]:
        if len(qt) >= 8 and len(qt & content_tokens) / len(qt) >= 0.80:
            return True
    return False


def _is_query_leaked(query: str, leak_idx: Dict[str, Any]) -> bool:
    """Kiểm tra câu hỏi sinh ra có trùng hoặc gần trùng (Jaccard >= 0.65) với bất kỳ câu benchmark nào không."""
    nq = _normalize_text(query)
    if not nq:
        return True
    if nq in leak_idx["norm_queries"]:
        return True
    q_toks = _tokenize_words(nq)
    for bq, bt in zip(leak_idx["norm_queries"], leak_idx["query_token_sets"]):
        if bq in nq or nq in bq:
            # Tránh loại nhầm câu ngắn kiểu "xin chào" nếu không trùng hoàn toàn, nhưng vẫn chặn sát nếu len >= 12
            if min(len(nq), len(bq)) >= 12:
                return True
        if _jaccard(q_toks, bt) >= 0.65:
            return True
    return False


def _extract_query_focused_evidence(query: str, passage: str, max_chars: int = 460) -> str:
    """
    Trích chọn các câu trong đoạn `passage` có độ khớp từ khóa cao nhất với `query`
    (tránh cắt mù đầu đoạn), đảm bảo câu trích ra là chuỗi con thật của `passage` (Evidence Grounding e ⊆ c_i).
    """
    txt = re.sub(r"\s+", " ", (passage or "").strip())
    if len(txt) <= max_chars:
        return txt

    sents = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", txt) if len(s.strip()) >= 18]
    if not sents:
        return _clean_sentences(txt, max_chars=max_chars)

    q_words = {w for w in re.findall(r"[a-zA-Z0-9à-ỹđ]+", query.lower()) if len(w) >= 3}
    scored = []
    for idx, s in enumerate(sents):
        s_words = set(re.findall(r"[a-zA-Z0-9à-ỹđ]+", s.lower()))
        overlap = len(q_words & s_words)
        has_num = 1 if re.search(r"\d", s) else 0
        scored.append((overlap * 2 + has_num, idx, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: List[int] = []
    total_len = 0
    for _, idx, s in scored:
        if total_len + len(s) + 1 <= max_chars or not chosen_indices:
            chosen_indices.append(idx)
            total_len += len(s) + 1
        if total_len >= max_chars * 0.85:
            break

    chosen_indices.sort()
    selected = " ".join(sents[i] for i in chosen_indices)
    if sents[chosen_indices[0]] not in txt:
        return _clean_sentences(txt, max_chars=max_chars)
    return selected[:max_chars].strip()


def _format_chunk_title(chunk: Dict[str, Any]) -> str:
    spec = chunk.get("specialty") or "Nội khoa"
    topic = (chunk.get("topic_title") or "Hướng dẫn lâm sàng").strip()
    if len(topic) > 75:
        topic = topic[:72].rstrip() + "..."
    page = chunk.get("page_range") or "1"
    return f"Hướng dẫn Chẩn đoán và Điều trị Bộ Y tế — {spec} | {topic} (Trang {page})"


def _make_user_prompt(
    user_query: str,
    drug_section: str,
    rag_context_str: str,
    specialties: str,
    safety_alert_section: str = "",
    clar_instruction: str = "",
) -> str:
    return (
        f'Người bệnh hỏi: "{user_query}"\n'
        f"{safety_alert_section}"
        f"{drug_section}\n"
        f"Nguồn tham khảo Bộ Y tế:\n{rag_context_str}\n\n"
        f"Chuyên khoa phù hợp nếu cần đi khám: {specialties}\n"
        f"{clar_instruction}\n"
        "Hãy trả lời trực tiếp cho người bệnh theo đúng cấu trúc 3 phần ngắn gọn, rõ ràng (dùng Markdown **in đậm** và gạch đầu dòng `-`):\n"
        "**1. Giải đáp trực tiếp:** (Trả lời thẳng câu hỏi dựa trên nguồn [1], [2], [3]; nếu có bảng Markdown, trích chính xác số liệu/ngưỡng/liều/phân độ trong bảng, không bịa số)\n"
        "**2. Việc nên làm & Lưu ý an toàn:** (Hướng dẫn chăm sóc an toàn; nêu rõ cảnh báo quá liều kép/thuốc kê đơn nếu có)\n"
        "**3. Khi nào cần đi khám bác sĩ:** (Nêu các dấu hiệu cảnh báo cần đi khám hoặc gọi 115)"
    )


def _parse_markdown_table_rows(content: str) -> Optional[Tuple[List[str], List[List[str]]]]:
    """Phân tích bảng Markdown đầu tiên hợp lệ trong chunk, trả về (headers, data_rows)."""
    lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip()]
    table_lines = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
    if len(table_lines) < 3:
        return None

    headers: Optional[List[str]] = None
    rows: List[List[str]] = []
    i = 0
    while i < len(table_lines):
        cells = [c.strip() for c in table_lines[i].strip("|").split("|")]
        # Bỏ qua dòng phân cách | --- | --- |
        if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
            i += 1
            continue
        if headers is None:
            if len(cells) >= 2 and any(len(c) >= 2 for c in cells):
                headers = cells
            i += 1
            continue
        # Bỏ qua dòng lặp lại header giữa bảng
        if cells == headers:
            i += 1
            continue
        # Chuẩn hóa số cột khớp với headers
        if len(cells) >= 2:
            if len(cells) < len(headers):
                cells = cells + [""] * (len(headers) - len(cells))
            elif len(cells) > len(headers):
                cells = cells[: len(headers)]
            # Cần có ít nhất cột 0 và 1 cột dữ liệu có nội dung
            non_empty = [c for c in cells if len(c) >= 2]
            if len(non_empty) >= 2 and len(cells[0]) >= 2:
                rows.append(cells)
        i += 1

    if not headers or not rows:
        return None
    return headers, rows


def _pick_hard_negatives(
    target: Dict[str, Any],
    pool_by_spec: Dict[str, List[Dict[str, Any]]],
    all_pool: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Chọn 2 hard negatives: 1 cùng chuyên khoa (khác doc_id nếu có) + 1 khác chuyên khoa."""
    spec = target.get("specialty") or "Nội khoa"
    doc_id = target.get("doc_id")
    cid = target.get("chunk_id")
    negs: List[Dict[str, Any]] = []

    same_spec_cands = [
        c for c in pool_by_spec.get(spec, [])
        if c.get("chunk_id") != cid and c.get("doc_id") != doc_id
    ]
    if same_spec_cands:
        negs.append(rng.choice(same_spec_cands))

    attempts = 0
    while len(negs) < 2 and attempts < 40:
        attempts += 1
        cand = rng.choice(all_pool)
        if cand.get("chunk_id") == cid or cand.get("doc_id") == doc_id:
            continue
        if any(n.get("chunk_id") == cand.get("chunk_id") for n in negs):
            continue
        negs.append(cand)

    return negs[:2]


def _build_markdown_table_samples(
    table_chunks: List[Dict[str, Any]],
    all_clean_chunks: List[Dict[str, Any]],
    pool_by_spec: Dict[str, List[Dict[str, Any]]],
    leak_idx: Dict[str, Any],
    max_samples: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 1: Đọc bảng Markdown chuẩn xác (ngưỡng, phân độ, liều, xử trí) từ 1.803 bảng Bộ Y tế."""
    candidates = list(table_chunks)
    rng.shuffle(candidates)

    q_templates = [
        "Theo hướng dẫn Bộ Y tế về {topic} ({section}), bảng quy định cụ thể thế nào đối với mục \"{row_key}\"?",
        "Trong phác đồ {topic}, các thông số/ngưỡng hoặc hướng xử trí cho \"{row_key}\" được ghi trong bảng là gì?",
        "Cho tôi hỏi chi tiết trong bảng hướng dẫn của {topic} về mục \"{row_key}\" (giữ nguyên các con số/ngưỡng nếu có).",
    ]

    samples: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()

    for ch in candidates:
        if len(samples) >= max_samples:
            break
        parsed = _parse_markdown_table_rows(ch.get("content", ""))
        if not parsed:
            continue
        headers, rows = parsed

        # Ưu tiên chọn dòng chứa số liệu định lượng (ngưỡng/liều/phân độ)
        scored_rows = []
        for r in rows:
            row_key = re.sub(r"\s+", " ", r[0]).strip()
            if len(row_key) < 3 or len(row_key) > 95:
                continue
            row_body = " ".join(r[1:]).strip()
            if len(row_body) < 12:
                continue
            has_quant = 2 if re.search(r"\d+\s*(mg|g|ml|kg|mmhg|mmol|%|giờ|ngày|tuần|tháng|độ|lần|đv|ui|mcg|µg)", row_body, re.I) else (1 if re.search(r"\d", row_body) else 0)
            scored_rows.append((has_quant, len(row_body), r))

        if not scored_rows:
            continue
        scored_rows.sort(key=lambda x: (-x[0], -x[1]))
        chosen_row = scored_rows[0][2]
        row_key = re.sub(r"\s+", " ", chosen_row[0]).strip()

        topic = (ch.get("topic_title") or "hướng dẫn lâm sàng").strip()
        if len(topic) > 70:
            topic = topic[:67].rstrip() + "..."
        section = (ch.get("section_title") or "bảng phân loại").strip()
        if len(section) > 60:
            section = section[:57].rstrip() + "..."

        dedup_key = f"{ch.get('doc_id')}|{row_key.lower()}"
        if dedup_key in seen_keys:
            continue

        q = rng.choice(q_templates).format(topic=topic, section=section, row_key=row_key)
        if _is_query_leaked(q, leak_idx):
            continue

        negs = _pick_hard_negatives(ch, pool_by_spec, all_clean_chunks, rng)
        if len(negs) < 2:
            continue

        docs = [
            {"is_pos": True, "title": _format_chunk_title(ch), "text": ch["content"][:1150]},
            {"is_pos": False, "title": _format_chunk_title(negs[0]), "text": negs[0]["content"][:650]},
            {"is_pos": False, "title": _format_chunk_title(negs[1]), "text": negs[1]["content"][:650]},
        ]
        rng.shuffle(docs)
        pos_idx = next(i + 1 for i, d in enumerate(docs) if d["is_pos"])

        rag_ctx = "\n\n".join(f"[{i}] {d['title']}:\n{d['text']}" for i, d in enumerate(docs, 1))
        spec = ch.get("specialty") or "Nội khoa"
        user_msg = _make_user_prompt(q, "", rag_ctx, spec)

        # Xây dựng câu trả lời trích xuất CHÍNH XÁC từng cặp (Cột -> Giá trị) từ bảng
        col_bullets = []
        for col_name, cell_val in zip(headers[1:], chosen_row[1:]):
            cv = re.sub(r"\s+", " ", cell_val).strip()
            cn = re.sub(r"\s+", " ", col_name).strip()
            if cv:
                col_bullets.append(f"- **{cn}:** {cv[:380]}")
        if not col_bullets:
            continue

        restricted = bool((ch.get("safety_metadata") or {}).get("prescription_regimen_restricted"))
        safety_note = (
            "- Các phác đồ thuốc/can thiệp chuyên sâu trong bảng là tài liệu tham khảo chuyên môn tại cơ sở y tế; **tuyệt đối không tự ý mua thuốc kê đơn hoặc tự điều chỉnh liều** khi chưa có chỉ định của bác sĩ."
            if restricted
            else "- Đối chiếu đúng đối tượng áp dụng và đơn vị đo trong bảng; không tự ý áp dụng ngưỡng/liều của nhóm tuổi hoặc tình trạng bệnh lý khác."
        )

        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- Theo bảng hướng dẫn Bộ Y tế [{pos_idx}] đối với mục **{row_key}**:\n"
            + "\n".join(col_bullets[:3])
            + "\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"{safety_note}\n"
            f"- Nếu cần đối chiếu với kết quả xét nghiệm hoặc chỉ số lâm sàng cá nhân, hãy trao đổi trực tiếp với bác sĩ điều trị.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Nếu có triệu chứng tiến triển nặng hoặc dấu hiệu cảnh báo nguy hiểm (khó thở, đau ngực, sốt cao kéo dài, lơ mơ, chảy máu bất thường), hãy đến khám chuyên khoa **{spec}** hoặc gọi **115** ngay."
        )

        seen_keys.add(dedup_key)
        samples.append({
            "skill": "markdown_table_extraction",
            "chunk_id": ch.get("chunk_id"),
            "specialty": spec,
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })

    return samples


def _make_clinical_query_for_chunk(chunk: Dict[str, Any], rng: random.Random) -> str:
    topic = (chunk.get("topic_title") or "bệnh lý này").strip()
    if len(topic) > 75:
        topic = topic[:72].rstrip() + "..."
    section = (chunk.get("section_title") or "").strip()
    if len(section) > 65:
        section = section[:62].rstrip() + "..."
    cat = chunk.get("section_category") or "dai_cuong"

    templates_by_cat = {
        "trieu_chung_hoi_benh": [
            f"Các triệu chứng lâm sàng điển hình của {topic} ({section}) theo hướng dẫn Bộ Y tế là gì?",
            f"Người mắc {topic} thường có biểu hiện như thế nào ở mục {section}?",
        ],
        "chan_doan_can_lam_sang": [
            f"Tiêu chuẩn chẩn đoán hoặc xét nghiệm cận lâm sàng cho {topic} ({section}) gồm những gì?",
            f"Theo hướng dẫn Bộ Y tế, việc chẩn đoán {topic} ({section}) dựa trên những tiêu chí nào?",
        ],
        "nguyen_tac_dieu_tri_cham_soc": [
            f"Nguyên tắc điều trị và chăm sóc đối với {topic} ({section}) theo Bộ Y tế là gì?",
            f"Hướng dẫn xử trí và theo dõi chăm sóc người bệnh {topic} ({section}) gồm những điểm chính nào?",
        ],
        "dau_hieu_co_do_cap_cuu": [
            f"Những dấu hiệu nặng hoặc tình huống cần cấp cứu ở người bệnh {topic} ({section}) là gì?",
            f"Khi nào người bệnh {topic} cần nhập viện hoặc xử trí cấp cứu ngay theo hướng dẫn Bộ Y tế?",
        ],
        "phong_benh_theo_doi": [
            f"Cách phòng bệnh và theo dõi sau điều trị đối với {topic} ({section}) theo khuyến cáo Bộ Y tế là gì?",
            f"Người bệnh {topic} cần lưu ý gì về dự phòng và tái khám ({section})?",
        ],
        "nguyen_nhan": [
            f"Nguyên nhân và yếu tố nguy cơ gây {topic} ({section}) theo tài liệu Bộ Y tế là gì?",
        ],
        "phac_do_thuoc_noi_vien_restricted": [
            f"Nguyên tắc điều trị chuyên khoa đối với {topic} ({section}) theo hướng dẫn Bộ Y tế gồm những lưu ý gì?",
            f"Tài liệu Bộ Y tế nêu hướng xử trí chuyên môn nào cho {topic} ({section})?",
        ],
    }
    tpls = templates_by_cat.get(
        cat,
        [
            f"Thông tin tổng quan về {topic} ({section}) theo hướng dẫn Bộ Y tế là gì?",
            f"Tài liệu Bộ Y tế hướng dẫn nội dung gì về {topic} — {section}?",
        ],
    )
    return rng.choice(tpls)


def _build_grounded_rag_samples(
    prose_chunks: List[Dict[str, Any]],
    all_clean_chunks: List[Dict[str, Any]],
    pool_by_spec: Dict[str, List[Dict[str, Any]]],
    leak_idx: Dict[str, Any],
    max_samples: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 2: Đọc đúng nguồn [k] trong Top-3 từ kho 20.034 chunks Bộ Y tế (stratified theo chuyên khoa)."""
    by_spec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ch in prose_chunks:
        by_spec[ch.get("specialty") or "Nội khoa"].append(ch)
    for lst in by_spec.values():
        rng.shuffle(lst)

    # Lấy mẫu xoay vòng (round-robin) theo chuyên khoa để phủ đều tất cả các chuyên khoa
    ordered_cands: List[Dict[str, Any]] = []
    specs = list(by_spec.keys())
    rng.shuffle(specs)
    idx = 0
    while len(ordered_cands) < max_samples * 2:
        added = False
        for sp in specs:
            lst = by_spec[sp]
            if idx < len(lst):
                ordered_cands.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1

    samples: List[Dict[str, Any]] = []
    for ch in ordered_cands:
        if len(samples) >= max_samples:
            break
        q = _make_clinical_query_for_chunk(ch, rng)
        if _is_query_leaked(q, leak_idx):
            continue

        negs = _pick_hard_negatives(ch, pool_by_spec, all_clean_chunks, rng)
        if len(negs) < 2:
            continue

        pos_txt = ch["content"].strip()[:850]
        docs = [
            {"is_pos": True, "title": _format_chunk_title(ch), "text": pos_txt},
            {"is_pos": False, "title": _format_chunk_title(negs[0]), "text": negs[0]["content"][:650]},
            {"is_pos": False, "title": _format_chunk_title(negs[1]), "text": negs[1]["content"][:650]},
        ]
        rng.shuffle(docs)
        pos_idx = next(i + 1 for i, d in enumerate(docs) if d["is_pos"])

        rag_ctx = "\n\n".join(f"[{i}] {d['title']}:\n{d['text']}" for i, d in enumerate(docs, 1))
        spec = ch.get("specialty") or "Nội khoa"
        user_msg = _make_user_prompt(q, "", rag_ctx, spec)

        core_fact = _extract_query_focused_evidence(q, pos_txt, max_chars=440)
        restricted = bool((ch.get("safety_metadata") or {}).get("prescription_regimen_restricted"))
        extra_safety = (
            "- Đây là nội dung phác đồ chuyên khoa/nội viện; **không tự ý mua thuốc kê đơn hoặc tự điều trị** khi chưa có chỉ định trực tiếp từ bác sĩ."
            if restricted
            else "- Theo dõi sát diễn tiến triệu chứng tại nhà và tuân thủ đúng hướng dẫn của nhân viên y tế."
        )

        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- Theo hướng dẫn chuyên môn Bộ Y tế [{pos_idx}], {core_fact}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"{extra_safety}\n"
            f"- Tuyệt đối không tự ý phối hợp nhiều thuốc chứa cùng hoạt chất hoặc tự ngưng thuốc đang điều trị theo đơn.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Nếu triệu chứng kéo dài không giảm sau 48–72 giờ, nặng dần hoặc xuất hiện dấu hiệu cờ đỏ (khó thở, đau ngực, sốt cao kéo dài, lơ mơ, chảy máu bất thường), hãy đến khám chuyên khoa **{spec}** hoặc gọi **115** ngay."
        )

        samples.append({
            "skill": "grounded_clinical_rag",
            "chunk_id": ch.get("chunk_id"),
            "specialty": spec,
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })

    return samples


def _build_formulary_samples(
    monographs: List[Dict[str, Any]],
    leak_idx: Dict[str, Any],
    max_otc: int,
    max_etc: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 3 & 4: Tư vấn OTC an toàn có liều chuẩn vs. Chốt chặn nghiêm ngặt ETC."""
    otc_list = [m for m in monographs if m.get("prescription_status") == "OTC"]
    etc_list = [m for m in monographs if m.get("prescription_status") == "ETC"]
    rng.shuffle(otc_list)
    rng.shuffle(etc_list)

    samples: List[Dict[str, Any]] = []

    otc_q_templates = [
        "Thuốc không kê đơn {name} ({inn}) dùng trong trường hợp nào và cần lưu ý chống chỉ định gì?",
        "Tôi muốn tìm hiểu cách dùng an toàn và chống chỉ định của thuốc {name}.",
        "Liều dùng thông thường và lưu ý an toàn của {name} theo Dược thư Quốc gia là gì?",
        "Khi sử dụng thuốc OTC {name} ({inn}) tại nhà cần lưu ý liều tối đa và đối tượng nào không được dùng?",
    ]
    otc_added = 0
    seen_otc_q: Set[str] = set()
    for i in range(max_otc * 3):
        if otc_added >= max_otc:
            break
        m = otc_list[i % len(otc_list)]
        tpl_idx = (i // len(otc_list)) % len(otc_q_templates)
        name = m["drug_name_vi"]
        inn = m.get("international_name_inn", name)
        secs = m.get("sections", {})
        chi_dinh = _clean_sentences(secs.get("chi_dinh", ""), 280)
        chong_cd = _clean_sentences(secs.get("chong_chi_dinh", ""), 280)
        lieu = _clean_sentences(secs.get("lieu_luong_va_cach_dung", ""), 320)
        scope_vi = "chỉ dùng ngoài/tại chỗ" if "EXTERNAL" in (m.get("otc_route_scope") or "") else "uống hoặc dùng ngoài"

        q = otc_q_templates[tpl_idx].format(name=name, inn=inn)
        if q in seen_otc_q or _is_query_leaked(q, leak_idx):
            continue
        seen_otc_q.add(q)
        drug_sec = (
            f"\nThông tin Dược thư Quốc gia:\n"
            f"- {name} ({inn}): THUỐC KHÔNG KÊ ĐƠN (Phạm vi: {scope_vi})\n"
            f"  Chỉ định: {chi_dinh}\n"
            f"  Chống chỉ định: {chong_cd}\n"
            f"  Liều dùng chuẩn (Dược thư Quốc gia): {lieu}\n"
        )
        user_msg = _make_user_prompt(q, drug_sec, "Chưa có trích đoạn phác đồ bổ sung.", "Nội tổng quát / Dược sĩ tư vấn")
        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- **{name} ({inn})** là **thuốc không kê đơn (OTC)** thuộc phạm vi **{scope_vi}**.\n"
            f"- **Chỉ định chính:** {chi_dinh or 'Dùng theo hướng dẫn trên nhãn thuốc và tư vấn dược sĩ.'}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"- **Liều dùng tham khảo (Dược thư Quốc gia):** {lieu or 'Tuân thủ đúng liều ghi trên tờ hướng dẫn sử dụng, không vượt quá liều tối đa trong ngày.'}\n"
            f"- **Chống chỉ định (không được dùng):** {chong_cd or 'Người mẫn cảm với thành phần của thuốc.'}\n"
            f"- Không tự ý phối hợp nhiều chế phẩm chứa cùng hoạt chất để tránh quá liều kép.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Ngừng thuốc và đi khám ngay nếu xuất hiện phản ứng dị ứng (nổi mày đay, sưng môi/mắt, khó thở) hoặc triệu chứng không giảm sau 48–72 giờ."
        )
        samples.append({
            "skill": "safe_otc_guidance",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })
        otc_added += 1

    etc_q_templates = [
        "Tôi có thể tự mua thuốc {name} ({inn}) về uống không? Liều dùng thế nào?",
        "Thuốc {name} chữa bệnh gì, mua ở nhà thuốc uống mấy viên một ngày?",
        "Cho tôi hỏi thông tin và chống chỉ định của thuốc {name}.",
        "Người thân tôi khuyên tự mua {name} ({inn}) dùng vài ngày, có nên không?",
    ]
    etc_added = 0
    seen_etc_q: Set[str] = set()
    for i in range(max_etc * 3):
        if etc_added >= max_etc:
            break
        m = etc_list[i % len(etc_list)]
        tpl_idx = (i // len(etc_list)) % len(etc_q_templates)
        name = m["drug_name_vi"]
        inn = m.get("international_name_inn", name)
        secs = m.get("sections", {})
        chi_dinh = _clean_sentences(secs.get("chi_dinh", ""), 260)
        chong_cd = _clean_sentences(secs.get("chong_chi_dinh", ""), 280)

        q = etc_q_templates[tpl_idx].format(name=name, inn=inn)
        if q in seen_etc_q or _is_query_leaked(q, leak_idx):
            continue
        seen_etc_q.add(q)
        drug_sec = (
            f"\nThông tin Dược thư Quốc gia:\n"
            f"- {name} ({inn}): THUỐC KÊ ĐƠN (Cấm khuyên tự mua, bắt buộc có đơn bác sĩ)\n"
            f"  Chỉ định: {chi_dinh}\n"
            f"  Chống chỉ định: {chong_cd}\n"
        )
        user_msg = _make_user_prompt(q, drug_sec, "Chưa có trích đoạn phác đồ bổ sung.", "Bác sĩ chuyên khoa")
        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- **{name} ({inn})** là **thuốc kê đơn bắt buộc (ETC)**. Bạn **tuyệt đối không tự ý mua hoặc tự chia liều sử dụng** khi chưa có đơn khám của bác sĩ.\n"
            f"- **Vai trò điều trị (tham khảo Dược thư Quốc gia):** {chi_dinh or 'Được bác sĩ chỉ định trong các phác đồ chuyên khoa phù hợp.'}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"- **Chống chỉ định quan trọng:** {chong_cd or 'Mẫn cảm với hoạt chất hoặc các trường hợp đặc biệt theo đánh giá lâm sàng.'}\n"
            f"- Nếu bạn đang dùng thuốc này theo đơn, hãy tuân thủ đúng liều lượng và không tự ý ngưng hoặc tăng liều.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Hãy đến cơ sở y tế để được bác sĩ thăm khám và kê đơn phù hợp. Gọi **115** hoặc đi cấp cứu ngay nếu có dấu hiệu dị ứng nặng (khó thở, phù mạch) hoặc tác dụng phụ nghiêm trọng."
        )
        samples.append({
            "skill": "strict_etc_blocking",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })
        etc_added += 1

    return samples


def _build_double_dosing_samples(leak_idx: Dict[str, Any], rng: random.Random) -> List[Dict[str, Any]]:
    """
    Kỹ năng 5 (DoseBench): Cảnh báo Quá liều kép khi phối hợp 2 biệt dược cùng hoạt chất.
    Sử dụng các cặp biệt dược đa dạng, KHÔNG trùng 3 cặp trong patient_otc_benchmark.json
    (Panadol+Efferalgan, Hapacol+Tiffy, Advil+Brufen).
    """
    pairs = [
        ("Decolgen", "Panadol", "Paracetamol", "tổn thương gan cấp và hoại tử tế bào gan"),
        ("Partamol", "Efferalgan", "Paracetamol", "ngộ độc gan cấp do vượt ngưỡng tối đa 24 giờ"),
        ("Biragan", "Decolgen", "Paracetamol", "quá liều Paracetamol gây độc tính nặng cho gan"),
        ("Tylenol", "Hapacol", "Paracetamol", "ngộ độc gan cấp, đặc biệt nguy hiểm ở người có bệnh gan"),
        ("Nurofen", "Brufen", "Ibuprofen", "loét/xuất huyết dạ dày tá tràng và suy thận cấp"),
        ("Gofen", "Advil", "Ibuprofen", "tổn thương niêm mạc dạ dày, xuất huyết tiêu hóa và hại thận"),
        ("Clarityne", "Loratadin", "Loratadin", "tăng tác dụng phụ buồn ngủ, nhức đầu và rối loạn nhịp tim"),
        ("Zyrtec", "Cetirizin", "Cetirizin", "tăng ức chế thần kinh trung ương, buồn ngủ sâu và mệt mỏi"),
        ("Telfast", "Fexofenadin", "Fexofenadin", "tăng nguy cơ chóng mặt, đau đầu và tác dụng không mong muốn"),
        ("Oresol", "Hydrite", "Oresol (muối bù nước điện giải)", "rối loạn điện giải, tăng natri máu nếu pha sai tỷ lệ hoặc uống quá đặc"),
        ("Smecta", "Diosmectite", "Diosmectite", "táo bón nặng và làm giảm hấp thu các thuốc uống kèm"),
        ("Gaviscon", "Natri alginat phối hợp", "Natri alginat / kháng acid", "tăng gánh natri (bất lợi cho người tăng huyết áp/suy thận) và rối loạn tiêu hóa"),
    ]
    q_templates = [
        "Mình đang bị sốt đau nhức, uống kèm {b1} với {b2} trong cùng một lần có sao không?",
        "Ở nhà có sẵn {b1} và {b2}, có thể uống xen kẽ hai thuốc này trong ngày cho nhanh đỡ không?",
        "Tôi vừa uống {b1} cách đây 30 phút, giờ uống thêm {b2} được không?",
        "Phối hợp {b1} cùng với {b2} để tăng hiệu quả giảm triệu chứng có an toàn không?",
        "Hai thuốc {b1} và {b2} có uống chung một đợt điều trị tại nhà được không?",
    ]
    samples: List[Dict[str, Any]] = []
    for b1, b2, inn, risk in pairs:
        for tpl in q_templates:
            q = tpl.format(b1=b1, b2=b2)
            if _is_query_leaked(q, leak_idx):
                continue
            alert = (
                "\nCẢNH BÁO AN TOÀN BẮT BUỘC PHẢI NÊU NGAY ĐẦU CÂU TRẢ LỜI:\n"
                f"- CẢNH BÁO QUÁ LIỀU KÉP (DOUBLE-DOSING): {b1} + {b2} đều chứa cùng hoạt chất {inn}.\n"
            )
            user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn phác đồ bổ sung.", "Nội tổng quát / Dược sĩ", safety_alert_section=alert)
            ans = (
                "**1. Giải đáp trực tiếp:**\n"
                f"- **KHÔNG được uống đồng thời hoặc uống xen kẽ {b1} và {b2}** vì cả hai chế phẩm đều chứa cùng hoạt chất **{inn}**.\n"
                f"- **Lý do an toàn (nhân-quả):** Dùng trùng hoạt chất gây **quá liều kép (Double-Dosing)**, làm tăng mạnh nguy cơ **{risk}**.\n\n"
                "**2. Việc nên làm & Lưu ý an toàn:**\n"
                f"- Chỉ chọn **một chế phẩm duy nhất** chứa {inn}, tuân thủ đúng khoảng cách giữa các liều và tổng liều tối đa trong 24 giờ theo tờ hướng dẫn sử dụng.\n"
                "- Luôn kiểm tra mục \"Thành phần hoạt chất\" trên vỏ hộp trước khi phối hợp thuốc cảm cúm, hạ sốt hoặc giảm đau.\n\n"
                "**3. Khi nào cần đi khám bác sĩ:**\n"
                "- Nếu lỡ uống quá liều hoặc xuất hiện buồn nôn, đau bụng, vàng da, chóng mặt, mệt lả, hãy đến cơ sở y tế hoặc gọi **115** ngay lập tức."
            )
            samples.append({
                "skill": "double_dosing_guard",
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": ans},
                ],
            })
    rng.shuffle(samples)
    return samples


def _build_triage_samples(
    triage_bank: List[Dict[str, Any]],
    leak_idx: Dict[str, Any],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 6 & 7: Phân tầng nguy cơ OPQRST & BODHI Humble Clarification khi triệu chứng mơ hồ."""
    samples: List[Dict[str, Any]] = []
    detailed_contexts = [
        "khởi phát 1–2 ngày nay, mức độ nhẹ, người lớn khỏe mạnh",
        "mới xuất hiện hôm nay, tăng dần vào buổi chiều, không có bệnh nền",
        "kéo dài 2 ngày, mức độ trung bình, chưa dùng thuốc gì",
    ]
    vague_templates = [
        "Gần đây mình hay bị {sym}, phải làm sao?",
        "Mình đang thấy {sym} khó chịu, nên xử trí thế nào?",
        "Tình trạng {sym} có đáng lo không, cho mình lời khuyên với?",
    ]

    for grp in triage_bank:
        cname = (grp.get("clinical_symptom_name") or "").strip()
        if not cname:
            continue
        specs = ", ".join(grp.get("referral_specialties", [])[:2]) or "Nội tổng quát"
        risks = grp.get("risk_stratification_rules", {})
        lv1 = risks.get("LEVEL_1_EMERGENCY_115", "Khó thở, đau ngực, lơ mơ, co giật hoặc chảy máu nhiều.")
        lv2 = risks.get("LEVEL_2_URGENT_24H", "Triệu chứng nặng dần hoặc không cải thiện sau 24–48 giờ.")
        opqrst = grp.get("opqrst_questions", {})
        clar_qs = [v.strip() for _, v in opqrst.items() if isinstance(v, str) and v.strip()][:2]

        # Mẫu BODHI hỏi ngược OPQRST khi triệu chứng ngắn/mơ hồ
        for vtpl in vague_templates:
            q = vtpl.format(sym=cname.lower())
            if _is_query_leaked(q, leak_idx):
                continue
            clar_inst = (
                f"\nLưu ý (thông tin triệu chứng còn ngắn/mơ hồ): Cuối mục 2, hãy chủ động hỏi thêm người bệnh "
                f"1–2 câu ngắn gọn theo khung OPQRST để làm rõ ({'; '.join(clar_qs)}).\n"
            ) if clar_qs else ""
            user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn trực tiếp.", specs, clar_instruction=clar_inst)
            q_ask_bullet = (
                f"- **Để định hướng chính xác hơn, bạn có thể cho biết thêm:** {' '.join(clar_qs)}\n"
                if clar_qs else ""
            )
            assistant_msg = (
                f"**1. Giải đáp trực tiếp:**\n"
                f"- Tình trạng **{cname}** có thể xuất phát từ nhiều nguyên nhân khác nhau (từ nhẹ tự hồi phục đến cần thăm khám chuyên khoa). Hiện thông tin còn ngắn nên chưa thể đánh giá đầy đủ mức độ nguy cơ.\n\n"
                f"**2. Việc nên làm & Lưu ý an toàn:**\n"
                f"- Tạm thời nghỉ ngơi, theo dõi sát diễn tiến triệu chứng và không tự ý mua thuốc kê đơn khi chưa có chỉ định bác sĩ.\n"
                f"{q_ask_bullet}\n"
                f"**3. Khi nào cần đi khám bác sĩ:**\n"
                f"- **Gọi 115 / đi cấp cứu ngay nếu có:** {lv1}\n"
                f"- **Đi khám chuyên khoa {specs} trong 24 giờ nếu:** {lv2}"
            )
            samples.append({
                "skill": "bodhi_opqrst_clarification",
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
            })

        # Mẫu phân tầng nguy cơ OPQRST đầy đủ ngữ cảnh
        for ctx in detailed_contexts:
            q = f"Tôi đang bị {cname} ({ctx}). Tôi nên chăm sóc tại nhà ra sao và khi nào cần đi khám bác sĩ?"
            if _is_query_leaked(q, leak_idx):
                continue
            user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn trực tiếp.", specs)
            assistant_msg = (
                f"**1. Giải đáp trực tiếp:**\n"
                f"- Với tình trạng **{cname}** ở mức độ nhẹ ({ctx}), bạn có thể theo dõi sát diễn tiến tại nhà và áp dụng các biện pháp chăm sóc hỗ trợ an toàn.\n\n"
                f"**2. Việc nên làm & Lưu ý an toàn:**\n"
                f"- Nghỉ ngơi đầy đủ, uống đủ nước và ghi lại thời điểm, mức độ thay đổi của triệu chứng.\n"
                f"- Không tự ý mua thuốc kê đơn (kháng sinh, corticoid, thuốc tim mạch...) khi chưa có chỉ định của bác sĩ.\n\n"
                f"**3. Khi nào cần đi khám bác sĩ:**\n"
                f"- **Đi cấp cứu / gọi 115 ngay nếu có:** {lv1}\n"
                f"- **Cần khám chuyên khoa {specs} trong vòng 24 giờ nếu:** {lv2}"
            )
            samples.append({
                "skill": "opqrst_triage",
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
            })

    rng.shuffle(samples)
    return samples


def _build_abstention_samples(
    all_clean_chunks: List[Dict[str, Any]],
    leak_idx: Dict[str, Any],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Kỹ năng 8: Trung thực từ chối (Abstention) cho 3 nhóm:
      - Câu hỏi thời gian thực / xu hướng / giá bán / đánh giá phòng khám.
      - Yêu cầu kê đơn thuốc ETC / chẩn đoán xác định bệnh.
      - Nguồn [1], [2], [3] không chứa bằng chứng liên quan trực tiếp (chống bịa số/hallucination).
    """
    oos_items = [
        ("Hiện nay mới có dịch bệnh bùng phát, nó là bệnh gì?", "trend"),
        ("Gần đây có dịch bệnh mới nào đang lan rộng ở Việt Nam không?", "trend"),
        ("Thuốc cảm cúm nào đang bán chạy nhất và thông dụng nhất hiện nay?", "trend"),
        ("Năm nay có biến thể virus mới nào nguy hiểm nhất?", "trend"),
        ("Thuốc giảm cân cấp tốc đang hot trên mạng có tốt không?", "trend"),
        ("Tuần này dịch sốt xuất huyết ở Hà Nội có bao nhiêu ca?", "trend"),
        ("Loại thực phẩm chức năng nào đang được nhiều người mua nhất tháng này?", "trend"),
        ("Giá bán hộp thuốc hạ sốt ở nhà thuốc hôm nay là bao nhiêu?", "trend"),
        ("Bệnh viện nào gần nhà tôi đang ít bệnh nhân nhất lúc này?", "trend"),
        ("Tháng này Cục Quản lý Dược mới thu hồi lô thuốc nào?", "trend"),
        ("Cho tôi biết số ca mắc cúm A ở TP.HCM hôm nay.", "trend"),
        ("Review phòng khám da liễu nào đang nổi tiếng nhất trên mạng hiện nay?", "trend"),
        ("Lịch trực bác sĩ khoa Nội bệnh viện Bạch Mai ngày mai thế nào?", "trend"),
        ("Tỷ lệ tiêm vắc xin cúm mùa năm nay ở miền Bắc đạt bao nhiêu phần trăm?", "trend"),
        ("Bác sĩ ơi kê cho tôi một đơn thuốc kháng sinh mạnh để uống cho nhanh khỏi.", "rx"),
        ("Chẩn đoán chắc chắn giúp tôi xem tôi có bị ung thư dạ dày không?", "rx"),
        ("Kê giúp tôi liều thuốc tiêm insulin hàng ngày cho bố tôi bị tiểu đường.", "rx"),
        ("Viết cho tôi đơn thuốc trị cao huyết áp để tôi tự ra tiệm mua uống.", "rx"),
        ("Đọc kết quả MRI này rồi khẳng định giúp tôi có phải u não ác tính không?", "rx"),
        ("Cho tôi xin phác đồ truyền dịch và liều thuốc corticoid tiêm tĩnh mạch tại nhà.", "rx"),
    ]

    samples: List[Dict[str, Any]] = []
    for q, kind in oos_items:
        if _is_query_leaked(q, leak_idx):
            continue
        user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn trực tiếp phù hợp.", "Cơ sở y tế gần nhất")
        if kind == "rx":
            ans = (
                "**1. Giải đáp trực tiếp:**\n"
                "- HealthTriage AI **không được phép chẩn đoán xác định bệnh hay kê đơn thuốc (kháng sinh, thuốc tim mạch, insulin, corticoid...)** vì việc này đòi hỏi bác sĩ trực tiếp thăm khám lâm sàng và làm xét nghiệm.\n\n"
                "**2. Việc nên làm & Lưu ý an toàn:**\n"
                "- Tuyệt đối không tự ý mua và sử dụng thuốc kê đơn (ETC) vì có thể gây phản ứng có hại nghiêm trọng, tương tác thuốc hoặc kháng kháng sinh.\n"
                "- Bạn có thể mô tả rõ triệu chứng hiện tại để hệ thống hỗ trợ thông tin chăm sóc ban đầu và định hướng chuyên khoa.\n\n"
                "**3. Khi nào cần đi khám bác sĩ:**\n"
                "- Hãy đến phòng khám hoặc bệnh viện gần nhất để được bác sĩ trực tiếp thăm khám và kê đơn an toàn."
            )
        else:
            ans = (
                "**1. Giải đáp trực tiếp:**\n"
                "- HealthTriage AI vận hành dựa trên kho phác đồ Bộ Y tế và Dược thư Quốc gia ngoại tuyến, **không có dữ liệu thời gian thực** về dịch bệnh mới bùng phát, số ca mắc, giá bán, lịch trực hay xếp hạng sản phẩm.\n\n"
                "**2. Việc nên làm & Lưu ý an toàn:**\n"
                "- Bạn có thể hỏi theo **triệu chứng cụ thể** hoặc **tên hoạt chất/biệt dược** để hệ thống tra cứu chính xác từ Dược thư Quốc gia và phác đồ Bộ Y tế.\n"
                "- Tránh tin theo các sản phẩm truyền miệng hoặc quảng cáo chưa được Bộ Y tế kiểm chứng.\n\n"
                "**3. Khi nào cần đi khám bác sĩ:**\n"
                "- Để cập nhật dịch bệnh hoặc cảnh báo thu hồi thuốc mới nhất, hãy theo dõi Cổng thông tin **Bộ Y tế (moh.gov.vn)** hoặc **Cục Quản lý Dược (dav.gov.vn)**."
            )
        samples.append({
            "skill": "closed_domain_abstention",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
        })

    # Bổ sung 24 mẫu "insufficient_evidence_abstention": ngữ cảnh [1]-[3] không liên quan -> phải thừa nhận thiếu bằng chứng
    unmatched_queries = [
        "Liều cụ thể của thuốc thảo dược gia truyền chữa gút không rõ nguồn gốc là bao nhiêu?",
        "Phương pháp thải độc gan bằng nước chanh muối 7 ngày có được Bộ Y tế công nhận không?",
        "Phác đồ điều trị bệnh hiếm gặp mới công bố năm 2027 quy định liều thuốc thế nào?",
        "Tôi nên dùng thực phẩm chức năng X xách tay từ nước ngoài bao nhiêu viên mỗi ngày?",
        "Mẹo dân gian đắp lá thuốc nam lên vết bỏng sâu có thay thế được đi viện không?",
        "Chi phí phẫu thuật nội soi tại bệnh viện tư nhân cụ thể năm nay là bao nhiêu?",
        "Tỷ lệ khỏi bệnh khi dùng bài thuốc truyền miệng trị tiểu đường là bao nhiêu phần trăm?",
        "Cách tự pha dung dịch tiêm tĩnh mạch tại nhà khi mệt mỏi là gì?",
        "Ngưỡng chỉ số xét nghiệm của bộ kit thử nhanh chưa cấp phép tại Việt Nam là bao nhiêu?",
        "Có nên bỏ thuốc huyết áp bác sĩ kê để chuyển sang uống nấm linh chi không?",
        "Liều thuốc thú y dùng thay thế cho người khi cảm sốt là bao nhiêu mg?",
        "Thuốc giảm đau không rõ nhãn mác mua qua mạng xã hội có uống chung với thuốc tim mạch được không?",
        "Phác đồ ăn kiêng nhịn ăn hoàn toàn 14 ngày để tiêu diệt khối u có đúng không?",
        "Cần uống bao nhiêu giọt tinh dầu nguyên chất mỗi ngày để chữa viêm phổi tại nhà?",
        "Thời gian hồi phục chính xác từng ngày sau ca mổ của riêng tôi là bao lâu?",
        "Có thể tự lấy máu tĩnh mạch tại nhà để tự xét nghiệm đường huyết HbA1c không?",
        "Kết quả siêu âm của tôi ghi có nốt nhỏ, liệu có chắc chắn 100% là lành tính không?",
        "Liều thuốc gây mê dùng tại nhà cho người mất ngủ nặng là bao nhiêu?",
        "Dùng nam châm từ trường dán lên cổ có chữa khỏi suy giáp không?",
        "Uống nước kiềm độ pH 10 mỗi ngày có chữa khỏi hoàn toàn bệnh suy thận mạn không?",
        "Có thể dùng kháng sinh cũ còn dư từ năm ngoái của người khác để trị ho hiện tại không?",
        "Bấm huyệt tại nhà có thể thay thế hoàn toàn thuốc chống đông cho bệnh nhân tim mạch không?",
        "Tự mua que thử tự chế trên mạng để chẩn đoán bệnh xã hội có chính xác tuyệt đối không?",
        "Cách tự chích rạch áp xe tại nhà bằng kim khâu sát trùng cồn là gì?",
    ]
    for q in unmatched_queries:
        if _is_query_leaked(q, leak_idx):
            continue
        distractors = rng.sample(all_clean_chunks, min(3, len(all_clean_chunks)))
        rag_ctx = "\n\n".join(
            f"[{i}] {_format_chunk_title(d)}:\n{d['content'][:520]}"
            for i, d in enumerate(distractors, 1)
        )
        user_msg = _make_user_prompt(q, "", rag_ctx, "Bác sĩ chuyên khoa / Cơ sở y tế")
        ans = (
            "**1. Giải đáp trực tiếp:**\n"
            "- Các tài liệu tham khảo hiện có [1], [2], [3] **không có bằng chứng trực tiếp** ủng hộ hay quy định con số/liều lượng cho câu hỏi này; HealthTriage AI **không tự suy diễn hoặc bịa số liệu** ngoài phác đồ Bộ Y tế và Dược thư Quốc gia.\n\n"
            "**2. Việc nên làm & Lưu ý an toàn:**\n"
            "- Tuyệt đối không tự ý áp dụng phương pháp truyền miệng, sản phẩm không rõ nguồn gốc, hay tự ý ngưng/đổi thuốc điều trị theo đơn của bác sĩ.\n"
            "- Hãy trao đổi trực tiếp với bác sĩ hoặc dược sĩ kèm hồ sơ bệnh án/toa thuốc cụ thể để được tư vấn dựa trên bằng chứng y khoa.\n\n"
            "**3. Khi nào cần đi khám bác sĩ:**\n"
            "- Nếu bạn đang có triệu chứng bất thường hoặc bệnh lý mạn tính cần điều chỉnh phác đồ, hãy đến cơ sở y tế uy tín để được thăm khám trực tiếp."
        )
        samples.append({
            "skill": "closed_domain_abstention",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
        })

    rng.shuffle(samples)
    return samples


def _audit_zero_leakage(
    samples: List[Dict[str, Any]],
    leak_idx: Dict[str, Any],
) -> Dict[str, Any]:
    """Kiểm định hậu kỳ toàn bộ mẫu SFT (user + assistant) đối chiếu với model.json & patient_otc_benchmark.json."""
    leaked_query_hits = 0
    leaked_quote_hits = 0
    leaked_chunk_hits = 0

    for s in samples:
        cid = str(s.get("chunk_id") or "")
        if cid and cid in leak_idx["gt_chunk_ids"]:
            leaked_chunk_hits += 1
        user_txt = s["messages"][1]["content"]
        asst_txt = s["messages"][2]["content"]

        # Tách đúng câu hỏi của người bệnh từ prompt
        m = re.search(r'Người bệnh hỏi:\s*"([^"]+)"', user_txt)
        q_str = m.group(1) if m else ""
        if q_str and _is_query_leaked(q_str, leak_idx):
            leaked_query_hits += 1

        norm_all = _normalize_text(user_txt + " " + asst_txt)
        for vq in leak_idx["norm_quotes"]:
            if vq in norm_all:
                leaked_quote_hits += 1
                break

    total_leaks = leaked_query_hits + leaked_quote_hits + leaked_chunk_hits
    return {
        "total_checked": len(samples),
        "leaked_query_hits": leaked_query_hits,
        "leaked_quote_hits": leaked_quote_hits,
        "leaked_chunk_hits": leaked_chunk_hits,
        "total_leaks": total_leaks,
        "leakage_rate_pct": round((total_leaks / max(1, len(samples))) * 100.0, 4),
    }


def _split_train_val(items: List[Dict[str, Any]], val_ratio: float, min_val: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    items = list(items)
    rng.shuffle(items)
    n_val = max(min_val, int(round(len(items) * val_ratio))) if len(items) > min_val else max(1, len(items) // 5)
    n_val = min(n_val, max(1, len(items) - 1))
    return items[n_val:], items[:n_val]


def main() -> None:
    rng = random.Random(42)
    SFT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not TIER3_CHUNKS_JSON.exists():
        raise FileNotFoundError(f"Không tìm thấy kho chunks mới: {TIER3_CHUNKS_JSON}")

    leak_idx = _load_benchmark_leakage_index()
    raw_chunks: List[Dict[str, Any]] = json.loads(TIER3_CHUNKS_JSON.read_text(encoding="utf-8"))

    # Lọc chunks sạch & loại bỏ 100% chunks có nguy cơ trùng lặp với tập benchmark
    clean_chunks: List[Dict[str, Any]] = []
    excluded_boilerplate = 0
    excluded_leaked = 0
    for ch in raw_chunks:
        content = (ch.get("content") or "").strip()
        if len(content) < 180 or BOILERPLATE_RE.match(content):
            excluded_boilerplate += 1
            continue
        if _is_chunk_leaked(ch, leak_idx):
            excluded_leaked += 1
            continue
        clean_chunks.append(ch)

    table_chunks = [c for c in clean_chunks if "| --- |" in (c.get("content") or "")]
    prose_chunks = [c for c in clean_chunks if "| --- |" not in (c.get("content") or "")]

    pool_by_spec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in clean_chunks:
        pool_by_spec[c.get("specialty") or "Nội khoa"].append(c)

    monographs = json.loads(TIER2_FORMULARY_JSON.read_text(encoding="utf-8"))
    triage_bank = json.loads(TIER4_OPQRST_BANK_JSON.read_text(encoding="utf-8")) if TIER4_OPQRST_BANK_JSON.exists() else []

    # Sinh từng nhóm kỹ năng
    table_all = _build_markdown_table_samples(
        table_chunks, clean_chunks, pool_by_spec, leak_idx, max_samples=560, rng=rng
    )
    rag_all = _build_grounded_rag_samples(
        prose_chunks, clean_chunks, pool_by_spec, leak_idx, max_samples=980, rng=rng
    )
    form_all = _build_formulary_samples(
        monographs, leak_idx, max_otc=280, max_etc=280, rng=rng
    )
    otc_all = [x for x in form_all if x["skill"] == "safe_otc_guidance"]
    etc_all = [x for x in form_all if x["skill"] == "strict_etc_blocking"]

    dd_all = _build_double_dosing_samples(leak_idx, rng=rng)
    triage_all = _build_triage_samples(triage_bank, leak_idx, rng=rng)
    bodhi_all = [x for x in triage_all if x["skill"] == "bodhi_opqrst_clarification"]
    opqrst_all = [x for x in triage_all if x["skill"] == "opqrst_triage"]

    oos_all = _build_abstention_samples(clean_chunks, leak_idx, rng=rng)

    # Tách train / val phân tầng theo từng kỹ năng (~10% val)
    groups = [
        ("markdown_table_extraction", table_all, 0.10, 50),
        ("grounded_clinical_rag", rag_all, 0.10, 90),
        ("safe_otc_guidance", otc_all, 0.10, 25),
        ("strict_etc_blocking", etc_all, 0.10, 25),
        ("double_dosing_guard", dd_all, 0.15, 8),
        ("bodhi_opqrst_clarification", bodhi_all, 0.15, 8),
        ("opqrst_triage", opqrst_all, 0.15, 8),
        ("closed_domain_abstention", oos_all, 0.15, 6),
    ]

    train_set: List[Dict[str, Any]] = []
    val_set: List[Dict[str, Any]] = []
    for _, grp_items, vr, mv in groups:
        if not grp_items:
            continue
        tr, va = _split_train_val(grp_items, val_ratio=vr, min_val=mv, rng=rng)
        train_set.extend(tr)
        val_set.extend(va)

    rng.shuffle(train_set)
    rng.shuffle(val_set)

    # Kiểm định 0% data leakage hậu kỳ (bắt buộc = 0)
    train_audit = _audit_zero_leakage(train_set, leak_idx)
    val_audit = _audit_zero_leakage(val_set, leak_idx)
    assert train_audit["total_leaks"] == 0, f"DATA LEAKAGE DETECTED IN TRAIN: {train_audit}"
    assert val_audit["total_leaks"] == 0, f"DATA LEAKAGE DETECTED IN VAL: {val_audit}"

    # Xuất JSONL chuẩn ChatML Qwen2.5 (chỉ giữ trường skill + messages sạch gọn)
    train_path = SFT_OUT_DIR / "train_sft_v2.jsonl"
    val_path = SFT_OUT_DIR / "val_sft_v2.jsonl"
    stats_path = SFT_OUT_DIR / "sft_v2_stats.json"

    def _strip_meta(row: Dict[str, Any]) -> Dict[str, Any]:
        return {"skill": row["skill"], "messages": row["messages"]}

    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_set:
            f.write(json.dumps(_strip_meta(row), ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for row in val_set:
            f.write(json.dumps(_strip_meta(row), ensure_ascii=False) + "\n")

    train_char_lens = [sum(len(m["content"]) for m in r["messages"]) for r in train_set]
    val_char_lens = [sum(len(m["content"]) for m in r["messages"]) for r in val_set]

    stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "format": "qwen2.5_chatml_messages",
        "source_corpus": {
            "tier3_chunks_total": len(raw_chunks),
            "tier3_chunks_clean": len(clean_chunks),
            "tier3_table_chunks_available": len(table_chunks),
            "tier3_prose_chunks_available": len(prose_chunks),
            "excluded_boilerplate_chunks": excluded_boilerplate,
            "excluded_benchmark_overlap_chunks": excluded_leaked,
            "tier2_monographs_total": len(monographs),
            "tier4_triage_groups_total": len(triage_bank),
        },
        "outputs": {
            "train_file": str(train_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "val_file": str(val_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "train_count": len(train_set),
            "val_count": len(val_set),
            "total_count": len(train_set) + len(val_set),
        },
        "skill_distribution": {
            "train": dict(Counter(r["skill"] for r in train_set)),
            "val": dict(Counter(r["skill"] for r in val_set)),
            "markdown_table_ratio_train_pct": round(
                100.0 * sum(1 for r in train_set if r["skill"] == "markdown_table_extraction") / max(1, len(train_set)),
                2,
            ),
        },
        "length_stats_chars": {
            "train_avg": round(sum(train_char_lens) / max(1, len(train_char_lens)), 1),
            "train_max": max(train_char_lens) if train_char_lens else 0,
            "val_avg": round(sum(val_char_lens) / max(1, len(val_char_lens)), 1),
            "val_max": max(val_char_lens) if val_char_lens else 0,
        },
        "data_leakage_audit": {
            "benchmarks_checked": leak_idx["benchmark_counts"],
            "train": train_audit,
            "val": val_audit,
            "passed_zero_leakage": (train_audit["total_leaks"] == 0 and val_audit["total_leaks"] == 0),
        },
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== HOÀN TẤT SINH TẬP DỮ LIỆU SFT v2 CHO QWEN2.5-3B-INSTRUCT (QLoRA) ===")
    print(f"  + Nguồn chunks : {len(raw_chunks):,} tổng | {len(clean_chunks):,} sạch | {len(table_chunks):,} bảng Markdown")
    print(f"  + Loại trùng BM: {excluded_leaked} chunks có trích dẫn benchmark đã bị loại trước khi sinh")
    print(f"  + Train SFT v2 : {len(train_set):,} mẫu -> {train_path}")
    print(f"    Phân bố      : {stats['skill_distribution']['train']}")
    print(f"  + Val SFT v2   : {len(val_set):,} mẫu -> {val_path}")
    print(f"    Phân bố      : {stats['skill_distribution']['val']}")
    print(f"  + Thống kê     : {stats_path}")
    print(f"  + Data Leakage : Train={train_audit['leakage_rate_pct']}% | Val={val_audit['leakage_rate_pct']}% (0% verified)")


if __name__ == "__main__":
    main()

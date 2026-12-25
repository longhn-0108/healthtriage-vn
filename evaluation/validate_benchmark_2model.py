"""Cross-Model Consistency & Document Grounding Validation (VietMed-MCQ protocol) via OpenRouter API.

Quy trình 2-model độc lập:
  - Model A (Generator): đã sinh (query, ground_truth_answer) từ chunk gốc.
  - Model B (Independent Solver — khác họ model, mặc định openai/gpt-4o qua OpenRouter):
      CHỈ đọc (query + source_chunk gốc), hoàn toàn KHÔNG thấy ground_truth_answer của Model A -> tự trả lời độc lập.
  - Stage 2 (Consistency & Grounding Judge):
      Đối chiếu Answer_A vs Answer_B với source_chunk gốc -> phân loại VERIFIED_GOLD / MINOR_DIFF_REVIEW / REJECT_OR_AMBIGUOUS.

Đầu ra:
  - data/benchmark/clinical_retrieval_gold.json   (chỉ giữ các ca VERIFIED_GOLD)
  - data/benchmark/clinical_retrieval_flagged.csv (các ca lệch/mơ hồ để loại hoặc gửi bác sĩ duyệt)
  - data/processed/benchmark_validation_report.json   (thống kê Agreement Rate, Grounding Rate, token usage)
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_DIR, TIER3_CHUNKS_JSON

DEFAULT_SOLVER_URL = os.getenv("SOLVER_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
DEFAULT_JUDGE_URL = os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
DEFAULT_INPUT = BENCHMARK_DIR / "clinical_retrieval_240_candidates.json"
DEFAULT_GOLD_OUT = BENCHMARK_DIR / "clinical_retrieval_gold.json"
DEFAULT_FLAGGED_CSV = BENCHMARK_DIR / "clinical_retrieval_flagged.csv"
DEFAULT_CHECKPOINT = BENCHMARK_DIR / ".validate_2model_checkpoint.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "processed" / "benchmark_validation_report.json"


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _parse_retry_after(resp: requests.Response, attempt: int) -> float:
    ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if ra:
        try:
            return max(2.0, min(90.0, float(ra) + 1.0))
        except ValueError:
            pass
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", resp.text, flags=re.I)
    if m:
        val = float(m.group(1))
        if m.group(2).lower() == "ms":
            val /= 1000.0
        return max(2.0, min(90.0, val + 1.5))
    return min(60.0, 8.0 * attempt)


def call_openrouter_json(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1600,
    timeout: int = 120,
    retries: int = 8,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://healthtriage-vn.local",
        "X-Title": "HealthTriage-VN 2-Model Benchmark Validator",
    }
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max(1600, max_tokens),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(base_url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                detail = resp.text[:160].replace("\n", " ")
                last_err = RuntimeError(f"HTTP {resp.status_code}: {detail}")
                wait_s = _parse_retry_after(resp, attempt)
                print(f"  [Retry {attempt}/{retries}] HTTP {resp.status_code}, chờ {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code in (400, 401, 403, 404):
                raise ValueError(f"Non-retryable HTTP {resp.status_code}: {resp.text[:300]}")
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            if not content.strip():
                raise ValueError(f"Empty content from {model} (usage={usage})")
            parsed = _extract_json_object(content)
            tok_stats = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)),
            }
            return parsed, tok_stats
        except ValueError as e:
            if "Non-retryable HTTP" in str(e):
                raise RuntimeError(f"API error ({model}): {e}") from e
            last_err = e
            if attempt < retries:
                time.sleep(2 * attempt)
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"API call failed after {retries} attempts ({model}): {last_err}")


SOLVER_SYSTEM = """Bạn là bác sĩ/dược sĩ lâm sàng độc lập đang thẩm định câu hỏi y khoa tiếng Việt.
QUY TẮC TUYỆT ĐỐI:
- CHỈ được sử dụng thông tin có trong ĐOẠN TÀI LIỆU GỐC được cung cấp. KHÔNG dùng kiến thức ngoài, KHÔNG suy đoán.
- Nếu tài liệu có bảng Markdown, đọc chính xác từng hàng/cột, giữ nguyên số liệu, ngưỡng, đơn vị và tên thuốc.
- Trả về DUY NHẤT một đối tượng JSON hợp lệ với đúng các trường:
{
  "answerable_from_context": true/false,
  "question_clarity": "clear" | "ambiguous" | "leaks_answer",
  "independent_answer": "Câu trả lời đầy đủ, chính xác, ngắn gọn bằng tiếng Việt dựa 100% vào đoạn tài liệu.",
  "extracted_key_facts": ["ý chốt 1 kèm số liệu/đơn vị", "ý chốt 2", "..."],
  "verbatim_evidence": "Trích nguyên văn 1-2 câu hoặc dòng bảng ngắn từ tài liệu chứng minh câu trả lời."
}"""

JUDGE_SYSTEM = """Bạn là kiểm định viên y khoa độc lập (Cross-Model Consistency Judge theo chuẩn VietMed-MCQ).
Nhiệm vụ: So sánh Đáp án A (Model tạo đề) và Đáp án B (Model giải độc lập) dựa trên ĐOẠN TÀI LIỆU GỐC.
Tiêu chuẩn chấm NGHIÊM NGẶT:
- "VERIFIED_GOLD": Cả A và B khớp nhau về ý nghĩa lâm sàng, số liệu, ngưỡng, đơn vị, tên thuốc; đồng thời đáp án được chứng minh trực tiếp trong tài liệu gốc và câu hỏi rõ ràng ("clear").
- "MINOR_DIFF_REVIEW": Cùng hướng đúng nhưng thiếu 1 chi tiết phụ hoặc có khác biệt nhỏ về cách diễn đạt cần chuyên gia xem lại.
- "REJECT_OR_AMBIGUOUS": Sai số liệu/đơn vị/chống chỉ định, mâu thuẫn giữa A và B, không đủ bằng chứng trong tài liệu, hoặc câu hỏi mơ hồ.
Trả về DUY NHẤT một đối tượng JSON hợp lệ:
{
  "answers_consistent": true/false,
  "numbers_and_units_match": true/false,
  "grounded_in_document": true/false,
  "verdict": "VERIFIED_GOLD" | "MINOR_DIFF_REVIEW" | "REJECT_OR_AMBIGUOUS",
  "reason": "Giải thích ngắn gọn 1 câu tiếng Việt."
}"""


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _extract_normalized_numbers(text: str) -> set:
    """Trích xuất số liệu kể cả khi dính liền đơn vị (500mg, 10ml, 24h, 0,5mg/kg) và chuẩn hóa số 0 đầu / dấu phân cách nghìn."""
    if not text:
        return set()
    # Thay narrow no-break space / non-breaking space bằng khoảng trắng thường
    cleaned = text.replace("\u202f", " ").replace("\u00a0", " ")
    raw_nums = re.findall(r"(?<!\d)\d+(?:[.,]\d+)?(?!\d)", cleaned)
    out = set()
    for n in raw_nums:
        # Nhận diện dấu chấm phân cách nghìn (vd: 1.000 -> 1000)
        if re.fullmatch(r"\d{1,3}\.\d{3}", n):
            no_sep = n.replace(".", "")
            out.add(no_sep)
            out.add(n)
            continue
        norm = n.replace(",", ".")
        # Chuẩn hóa số 0 thừa ở đầu (vd: 07 -> 7, 05 -> 5) nhưng giữ 0.5
        if "." in norm:
            int_part, frac_part = norm.split(".", 1)
            norm = f"{int(int_part)}.{frac_part.rstrip('0')}" if frac_part.rstrip("0") else str(int(int_part))
        else:
            norm = str(int(norm))
        out.add(norm)
    return out


def _deduplicate_gold_cases(gold_cases: List[Dict[str, Any]], similarity_threshold: float = 0.72) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Loại bỏ câu hỏi gần trùng lặp (ví dụ cùng hỏi 1 mốc thời gian/định nghĩa từ 2-3 PDF PHCN khác nhau)."""
    kept: List[Dict[str, Any]] = []
    kept_tokens: List[Tuple[set, str]] = []
    removed_ids: List[str] = []

    for c in gold_cases:
        q_norm = _norm_ws(c.get("query", ""))
        a_norm = _norm_ws(c.get("ground_truth_answer", ""))
        q_toks = set(w for w in re.findall(r"[\w]+", q_norm) if len(w) > 1)
        qa_toks = set(w for w in re.findall(r"[\w]+", q_norm + " " + a_norm) if len(w) > 1)
        is_dup = False
        for prev_q_toks, prev_a_norm in kept_tokens:
            if not q_toks or not prev_q_toks:
                continue
            jaccard_q = len(q_toks & prev_q_toks) / max(len(q_toks | prev_q_toks), 1)
            if jaccard_q >= similarity_threshold:
                is_dup = True
                break
            # Nếu câu hỏi hơi khác cách diễn đạt (Jaccard >= 0.55) nhưng đáp án gần như giống hệt
            if jaccard_q >= 0.55 and prev_a_norm:
                prev_a_toks = set(w for w in re.findall(r"[\w]+", prev_a_norm) if len(w) > 1)
                a_toks = set(w for w in re.findall(r"[\w]+", a_norm) if len(w) > 1)
                if a_toks and prev_a_toks:
                    jaccard_a = len(a_toks & prev_a_toks) / max(len(a_toks | prev_a_toks), 1)
                    if jaccard_a >= 0.68:
                        is_dup = True
                        break
        if is_dup:
            removed_ids.append(c["case_id"])
        else:
            kept.append(c)
            kept_tokens.append((q_toks, a_norm))
    return kept, removed_ids


def verify_citation_and_numbers(
    context_text: str,
    answer_a: str,
    answer_b: str,
    verbatim_evidence: str,
) -> Dict[str, Any]:
    """Cổng kiểm chứng xác định (không dùng LLM): kiểm tra trích dẫn nguyên văn & chống bịa số liệu."""
    ctx_norm = _norm_ws(context_text)
    ev_norm = _norm_ws(verbatim_evidence)

    # 1. Kiểm tra verbatim_evidence có tồn tại thực sự trong chunk gốc không
    verbatim_ok = False
    if len(ev_norm) >= 15:
        if ev_norm in ctx_norm:
            verbatim_ok = True
        else:
            ev_words = [w for w in re.findall(r"[\w]+", ev_norm) if len(w) > 1]
            ctx_words = set(re.findall(r"[\w]+", ctx_norm))
            if ev_words and (sum(1 for w in ev_words if w in ctx_words) / len(ev_words)) >= 0.80:
                verbatim_ok = True

    # 2. Kiểm tra mọi con số trong Đáp án A và B có tồn tại trong chunk gốc không (chống cả A & B cùng bịa số)
    ctx_nums = _extract_normalized_numbers(context_text)
    ans_nums = _extract_normalized_numbers(answer_a + " " + answer_b)
    # Bỏ qua số thứ tự rất nhỏ 1, 2, 3, 4 nếu chỉ là số đếm mục liệt kê
    ungrounded = sorted(n for n in ans_nums if n not in ctx_nums and n not in {"1", "2", "3", "4"})

    return {
        "verbatim_verified_in_chunk": verbatim_ok,
        "ungrounded_numbers": ungrounded,
        "deterministic_grounding_passed": verbatim_ok and (len(ungrounded) == 0),
    }


def load_chunk_map() -> Dict[str, Dict[str, Any]]:
    with open(TIER3_CHUNKS_JSON, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return {c["chunk_id"]: c for c in chunks}


def load_checkpoint(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "case_id" in rec:
                    done[rec["case_id"]] = rec
    return done


def _infer_model_family(model_name: str) -> str:
    m = (model_name or "").lower()
    for fam, keys in (
        ("meta", ("llama", "meta-llama")),
        ("google", ("gemini", "gemma")),
        ("openai", ("gpt-", "openai/", "o1", "o3")),
        ("alibaba", ("qwen",)),
        ("anthropic", ("claude",)),
        ("deepseek", ("deepseek",)),
        ("mistral", ("mistral", "mixtral")),
    ):
        if any(k in m for k in keys):
            return fam
    return m.split("/")[0] if "/" in m else m


def _assert_independent_model_families(solver_model: str, judge_model: str) -> None:
    f_solver = _infer_model_family(solver_model)
    f_judge = _infer_model_family(judge_model)
    if f_solver == f_judge:
        raise ValueError(
            f"Vi phạm nguyên tắc 2 họ model độc lập: Solver ('{solver_model}' -> '{f_solver}') "
            f"và Judge ('{judge_model}' -> '{f_judge}') cùng họ model! "
            "Hãy chọn 2 họ khác nhau (VD: Groq llama-3.3-70b-versatile + AI Studio gemini-2.5-flash)."
        )


def resolve_api_key(base_url: str) -> Tuple[str, str]:
    url_low = base_url.lower()
    if "generativelanguage.googleapis.com" in url_low:
        candidates = ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    elif "openrouter.ai" in url_low:
        candidates = ["OPENROUTER_API_KEY"]
    elif "groq.com" in url_low:
        candidates = ["GROQ_API_KEY"]
    elif "azure.com" in url_low or "github" in url_low:
        candidates = ["GITHUB_TOKEN", "GITHUB_MODELS_API_KEY"]
    elif "cerebras.ai" in url_low:
        candidates = ["CEREBRAS_API_KEY"]
    elif "mistral.ai" in url_low:
        candidates = ["MISTRAL_API_KEY"]
    else:
        candidates = ["OMNIROUTE_API_KEY", "OPENROUTER_API_KEY"]

    for env_name in candidates:
        val = (os.getenv(env_name) or "").strip()
        if val:
            return val, env_name
    raise RuntimeError(f"Thiếu API key ({' / '.join(candidates)}) trong .env cho URL {base_url}!")


def run_validation(
    input_path: Path,
    solver_url: str,
    judge_url: str,
    solver_model: str,
    judge_model: str,
    limit: Optional[int],
    reset_checkpoint: bool,
    delay_sec: float = 3.5,
    reprocess_checkpoint: bool = False,
) -> Dict[str, Any]:
    if not reprocess_checkpoint:
        _assert_independent_model_families(solver_model, judge_model)
        solver_key, solver_key_src = resolve_api_key(solver_url)
        judge_key, judge_key_src = resolve_api_key(judge_url)
        print(f"Solver Endpoint: {solver_url} | Key: {solver_key_src}", flush=True)
        print(f"Judge  Endpoint: {judge_url} | Key: {judge_key_src}", flush=True)
    else:
        solver_key = judge_key = ""
        print("=== Chế độ --reprocess-checkpoint: Chỉ chạy lại Code Gate & Lọc trùng cục bộ (0 API call) ===", flush=True)

    with open(input_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    chunk_map = load_chunk_map()

    if reset_checkpoint and not reprocess_checkpoint and DEFAULT_CHECKPOINT.exists():
        DEFAULT_CHECKPOINT.unlink()

    checkpoint = load_checkpoint(DEFAULT_CHECKPOINT)
    target_cases = cases[:limit] if limit else cases
    total = len(target_cases)
    print(f"=== 2-Model Consistency Validation ({total} cases) ===", flush=True)
    print(f"Solver (Model B): {solver_model} | Judge: {judge_model} | Resumed: {len(checkpoint)}", flush=True)

    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    t0 = time.perf_counter()

    if reprocess_checkpoint:
        rescued_count = 0
        for case in target_cases:
            cid = case["case_id"]
            rec = checkpoint.get(cid)
            if not rec:
                continue
            chunk_ids = case.get("ground_truth_chunk_ids", [])
            ctx_parts = []
            for ch_id in chunk_ids:
                ch = chunk_map.get(ch_id)
                if ch:
                    ctx_parts.append(f"[{ch['filename']} | Trang {ch['page_range']}]\n{ch['context_header']}\n{ch['content']}")
            context_text = "\n\n---\n\n".join(ctx_parts)
            s = rec.get("solver") or {}
            j = rec.get("judge") or {}
            det_check = verify_citation_and_numbers(
                context_text=context_text,
                answer_a=case.get("ground_truth_answer", ""),
                answer_b=s.get("independent_answer", ""),
                verbatim_evidence=s.get("verbatim_evidence", ""),
            )
            old_verdict = rec.get("verdict")
            verdict = j.get("verdict", "MINOR_DIFF_REVIEW")
            reason = j.get("reason", "")
            if not s.get("answerable_from_context", True) or s.get("question_clarity") != "clear":
                if verdict == "VERIFIED_GOLD":
                    verdict = "MINOR_DIFF_REVIEW"
            if not det_check["deterministic_grounding_passed"] and verdict == "VERIFIED_GOLD":
                verdict = "MINOR_DIFF_REVIEW"
                reason = f"[Code Gate] Trích dẫn/số liệu chưa khớp nguyên văn (ungrounded_nums={det_check['ungrounded_numbers']}). {reason}"
            if old_verdict != "VERIFIED_GOLD" and verdict == "VERIFIED_GOLD":
                rescued_count += 1
            rec["verdict"] = verdict
            rec["reason"] = reason
            rec["deterministic_check"] = det_check
        print(f"Đã cứu được {rescued_count} ca từ MINOR_DIFF_REVIEW -> VERIFIED_GOLD sau khi sửa regex số/đơn vị.", flush=True)
    else:
        with open(DEFAULT_CHECKPOINT, "a", encoding="utf-8") as ck_f:
            for idx, case in enumerate(target_cases, start=1):
                cid = case["case_id"]
                if cid in checkpoint:
                    continue

                chunk_ids = case.get("ground_truth_chunk_ids", [])
                ctx_parts = []
                for ch_id in chunk_ids:
                    ch = chunk_map.get(ch_id)
                    if ch:
                        ctx_parts.append(f"[{ch['filename']} | Trang {ch['page_range']}]\n{ch['context_header']}\n{ch['content']}")
                context_text = "\n\n---\n\n".join(ctx_parts)
                if not context_text.strip():
                    rec = {
                        "case_id": cid,
                        "verdict": "REJECT_OR_AMBIGUOUS",
                        "reason": "Không tìm thấy source chunk gốc theo ground_truth_chunk_ids.",
                        "solver": {},
                        "judge": {},
                    }
                    checkpoint[cid] = rec
                    ck_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ck_f.flush()
                    continue

                # Stage 1: Independent Solver (giấu hoàn toàn ground_truth_answer của Model A)
                solver_user = f"ĐOẠN TÀI LIỆU GỐC:\n{context_text}\n\nCÂU HỎI:\n{case['query']}"
                solver_out, u1 = call_openrouter_json(solver_key, solver_url, solver_model, SOLVER_SYSTEM, solver_user)
                if delay_sec > 0 and solver_url == judge_url:
                    time.sleep(delay_sec)

                # Stage 2: Consistency & Grounding Judge
                judge_user = (
                    f"ĐOẠN TÀI LIỆU GỐC:\n{context_text}\n\n"
                    f"CÂU HỎI:\n{case['query']}\n\n"
                    f"ĐÁP ÁN A (Model tạo đề):\n{case.get('ground_truth_answer', '')}\n"
                    f"Các ý chốt A: {json.dumps(case.get('required_answer_elements', []), ensure_ascii=False)}\n\n"
                    f"ĐÁP ÁN B (Model giải độc lập - {solver_model}):\n{solver_out.get('independent_answer', '')}\n"
                    f"Đánh giá độ rõ câu hỏi của B: {solver_out.get('question_clarity')} | Trả lời được từ tài liệu: {solver_out.get('answerable_from_context')}"
                )
                judge_out, u2 = call_openrouter_json(judge_key, judge_url, judge_model, JUDGE_SYSTEM, judge_user)

                for k in usage_totals:
                    usage_totals[k] += u1.get(k, 0) + u2.get(k, 0)

                det_check = verify_citation_and_numbers(
                    context_text=context_text,
                    answer_a=case.get("ground_truth_answer", ""),
                    answer_b=solver_out.get("independent_answer", ""),
                    verbatim_evidence=solver_out.get("verbatim_evidence", ""),
                )

                verdict = judge_out.get("verdict", "MINOR_DIFF_REVIEW")
                reason = judge_out.get("reason", "")
                if not solver_out.get("answerable_from_context", True) or solver_out.get("question_clarity") != "clear":
                    if verdict == "VERIFIED_GOLD":
                        verdict = "MINOR_DIFF_REVIEW"
                if not det_check["deterministic_grounding_passed"] and verdict == "VERIFIED_GOLD":
                    verdict = "MINOR_DIFF_REVIEW"
                    reason = f"[Code Gate] Trích dẫn/số liệu chưa khớp nguyên văn (ungrounded_nums={det_check['ungrounded_numbers']}). {reason}"

                citations = [
                    {
                        "chunk_id": ch_id,
                        "filename": chunk_map[ch_id]["filename"],
                        "page_range": chunk_map[ch_id]["page_range"],
                        "section": chunk_map[ch_id]["context_header"],
                    }
                    for ch_id in chunk_ids
                    if ch_id in chunk_map
                ]

                rec = {
                    "case_id": cid,
                    "verdict": verdict,
                    "reason": reason,
                    "citations": citations,
                    "deterministic_check": det_check,
                    "solver": solver_out,
                    "judge": judge_out,
                }
                checkpoint[cid] = rec
                ck_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ck_f.flush()

                print(f"[{idx:03d}/{total:03d}] {cid} -> {verdict:20s} | {rec['reason'][:80]}", flush=True)
                if delay_sec > 0:
                    time.sleep(delay_sec)

    # Tổng hợp đầu ra Gold JSON + Flagged CSV + Per-Specialty Breakdown + Report
    gold_cases: List[Dict[str, Any]] = []
    flagged_rows: List[Dict[str, Any]] = []
    counts = {"VERIFIED_GOLD": 0, "MINOR_DIFF_REVIEW": 0, "REJECT_OR_AMBIGUOUS": 0}
    by_specialty_stats: Dict[str, Dict[str, int]] = {}
    consistent_cnt = 0
    grounded_cnt = 0
    clear_cnt = 0

    for case in target_cases:
        cid = case["case_id"]
        rec = checkpoint.get(cid, {})
        v = rec.get("verdict", "REJECT_OR_AMBIGUOUS")
        counts[v] = counts.get(v, 0) + 1
        sp_key = case.get("specialty_group") or case.get("specialty") or "Khác"
        sp_bucket = by_specialty_stats.setdefault(sp_key, {"total": 0, "VERIFIED_GOLD": 0, "flagged": 0})
        sp_bucket["total"] += 1
        if v == "VERIFIED_GOLD":
            sp_bucket["VERIFIED_GOLD"] += 1
        else:
            sp_bucket["flagged"] += 1
        j = rec.get("judge", {})
        s = rec.get("solver", {})
        if j.get("answers_consistent"):
            consistent_cnt += 1
        if j.get("grounded_in_document"):
            grounded_cnt += 1
        if s.get("question_clarity") == "clear":
            clear_cnt += 1

        if v == "VERIFIED_GOLD":
            enriched = dict(case)
            ev_b = (s.get("verbatim_evidence") or "").strip()
            if ev_b and enriched.get("ground_truth_passages"):
                new_passages = [dict(p) for p in enriched["ground_truth_passages"]]
                new_passages[0]["verbatim_supporting_quote"] = ev_b
                enriched["ground_truth_passages"] = new_passages
            enriched["validation_meta"] = {
                "protocol": "VietMed-MCQ 2-Model Consistency + Deterministic Citation Gate",
                "solver_model": solver_model,
                "judge_model": judge_model,
                "verdict": v,
                "answers_consistent": True,
                "grounded_in_document": True,
                "citations": rec.get("citations", []),
                "verbatim_evidence_model_b": s.get("verbatim_evidence", ""),
                "deterministic_check": rec.get("deterministic_check", {}),
            }
            gold_cases.append(enriched)
        else:
            cits = rec.get("citations", [])
            cit_str = "; ".join(f"{c['filename']} (tr.{c['page_range']})" for c in cits)
            flagged_rows.append({
                "case_id": cid,
                "verdict": v,
                "specialty": case.get("specialty", ""),
                "citation_source": cit_str,
                "query": case.get("query", ""),
                "answer_model_a": case.get("ground_truth_answer", ""),
                "answer_model_b": s.get("independent_answer", ""),
                "verbatim_evidence_b": s.get("verbatim_evidence", ""),
                "ungrounded_numbers": ", ".join((rec.get("deterministic_check") or {}).get("ungrounded_numbers", [])),
                "question_clarity": s.get("question_clarity", ""),
                "reason": rec.get("reason", ""),
            })

    gold_cases, dedup_removed_ids = _deduplicate_gold_cases(gold_cases)
    if dedup_removed_ids:
        print(f"Đã lọc {len(dedup_removed_ids)} câu hỏi gần trùng lặp khỏi bộ Gold: {dedup_removed_ids}", flush=True)

    with open(DEFAULT_GOLD_OUT, "w", encoding="utf-8") as f:
        json.dump(gold_cases, f, ensure_ascii=False, indent=2)

    with open(DEFAULT_FLAGGED_CSV, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "case_id", "verdict", "specialty", "citation_source", "query",
            "answer_model_a", "answer_model_b", "verbatim_evidence_b",
            "ungrounded_numbers", "question_clarity", "reason",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flagged_rows)

    report = {
        "input_file": str(input_path.name),
        "total_evaluated": total,
        "solver_model": solver_model,
        "judge_model": judge_model,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "verdict_counts": counts,
        "deduplicated_removed_count": len(dedup_removed_ids),
        "deduplicated_removed_ids": dedup_removed_ids,
        "final_gold_count": len(gold_cases),
        "by_specialty_breakdown": by_specialty_stats,
        "gold_pass_rate_pct": round(counts["VERIFIED_GOLD"] / max(total, 1) * 100, 2),
        "cross_model_agreement_rate_pct": round(consistent_cnt / max(total, 1) * 100, 2),
        "document_grounding_rate_pct": round(grounded_cnt / max(total, 1) * 100, 2),
        "question_clarity_rate_pct": round(clear_cnt / max(total, 1) * 100, 2),
        "token_usage_this_run": usage_totals,
        "outputs": {
            "gold_benchmark": str(DEFAULT_GOLD_OUT),
            "flagged_csv": str(DEFAULT_FLAGGED_CSV),
        },
    }
    with open(DEFAULT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== TỔNG KẾT KIỂM ĐỊNH 2-MODEL ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def export_gold_by_specialty(gold_path: Path) -> None:
    """Tách file Gold thành các CSV theo từng cụm chuyên khoa để gửi Expert Proof."""
    with open(gold_path, "r", encoding="utf-8") as f:
        gold = json.load(f)
    out_dir = BENCHMARK_DIR / "expert_review_by_specialty"
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for c in gold:
        grp = c.get("specialty_group") or re.sub(r"[^\w]+", "_", c.get("specialty", "khac"))
        grouped.setdefault(grp, []).append(c)
    for grp, items in sorted(grouped.items()):
        csv_path = out_dir / f"expert_review_{grp}.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "case_id", "specialty", "category", "risk_level", "citation_source",
                "query", "ground_truth_answer", "verbatim_evidence_model_b", "expert_verdict_OK_or_FIX", "expert_note"
            ])
            w.writeheader()
            for it in items:
                vm = it.get("validation_meta") or {}
                cits = "; ".join(f"{x['filename']} (tr.{x['page_range']})" for x in vm.get("citations", []))
                w.writerow({
                    "case_id": it["case_id"],
                    "specialty": it.get("specialty", ""),
                    "category": it.get("category", ""),
                    "risk_level": it.get("risk_level", ""),
                    "citation_source": cits,
                    "query": it.get("query", ""),
                    "ground_truth_answer": it.get("ground_truth_answer", ""),
                    "verbatim_evidence_model_b": vm.get("verbatim_evidence_model_b", ""),
                    "expert_verdict_OK_or_FIX": "",
                    "expert_note": "",
                })
    print(f"Đã xuất {len(grouped)} file CSV theo chuyên khoa vào {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Validate clinical benchmark using 2-Model Consistency (Groq + Google AI Studio)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--base-url", type=str, default=None, help="Dùng chung 1 URL cho cả Solver & Judge (nếu muốn)")
    parser.add_argument("--solver-base-url", type=str, default=DEFAULT_SOLVER_URL, help="Chat completions URL cho Solver (mặc định Groq)")
    parser.add_argument("--judge-base-url", type=str, default=DEFAULT_JUDGE_URL, help="Chat completions URL cho Judge (mặc định Google AI Studio)")
    parser.add_argument("--model", type=str, default="openai/gpt-oss-120b", help="Model B giải độc lập (khác họ Judge)")
    parser.add_argument("--judge-model", type=str, default="qwen/qwen3.8-27b", help="Model chấm đồng thuận (khác họ Solver)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ kiểm thử N câu đầu (vd --limit 5)")
    parser.add_argument("--delay", type=float, default=3.5, help="Số giây nghỉ giữa các lần gọi API để tránh 429 TPM")
    parser.add_argument("--list-models", action="store_true", help="Liệt kê danh sách model đang hoạt động tại --solver-base-url")
    parser.add_argument("--export-by-specialty", action="store_true", help="Xuất thêm các file CSV Gold theo từng chuyên khoa cho Expert Proof")
    parser.add_argument("--reprocess-checkpoint", action="store_true", help="Chỉ chạy lại Code Gate (regex số/trích dẫn) & lọc trùng từ checkpoint đã có (0 API call)")
    parser.add_argument("--reset", action="store_true", help="Xóa checkpoint cũ và chạy lại từ đầu")
    args = parser.parse_args()
    solver_base = (args.base_url or args.solver_base_url).rstrip("/")
    judge_base = (args.base_url or args.judge_base_url).rstrip("/")
    if args.list_models:
        for label, b_url in (("Solver", solver_base), ("Judge", judge_base)):
            api_key, key_source = resolve_api_key(b_url)
            models_url = b_url.removesuffix("/chat/completions") + "/models"
            r = requests.get(models_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
            r.raise_for_status()
            ids = sorted(m["id"] for m in r.json().get("data", []))
            print(f"[{label}] Models available at {models_url} (key={key_source}):")
            for mid in ids:
                print(" ", mid)
        return
    solver_url = solver_base if solver_base.endswith("/chat/completions") else (solver_base + "/chat/completions")
    judge_url = judge_base if judge_base.endswith("/chat/completions") else (judge_base + "/chat/completions")
    run_validation(
        args.input, solver_url, judge_url, args.model, args.judge_model,
        args.limit, args.reset, args.delay, reprocess_checkpoint=args.reprocess_checkpoint,
    )
    if args.export_by_specialty and DEFAULT_GOLD_OUT.exists():
        export_gold_by_specialty(DEFAULT_GOLD_OUT)


if __name__ == "__main__":
    main()

r"""Patient-Facing Primary Care Retrieval Benchmark Generator (240 candidates -> ~200 VERIFIED_GOLD across 8 daily-life health groups).

Quy trình chuẩn chống Data Leakage & bám sát nhu cầu thực tế tuyến cơ sở:
  1. Đọc kho chunk sạch (43 PDF bệnh phổ biến + 22 hướng dẫn Home Care) từ data/chunks/tier3_clinical_knowledge_chunks.json.
  2. LOẠI BỎ tuyệt đối:
     - Toàn bộ chunk nội viện (`prescription_regimen_restricted == True`).
     - Toàn bộ đoạn liên quan tiêm/truyền tĩnh mạch, hóa trị, ICU, thở máy, lọc máu, ngưỡng sinh hóa sâu (`NT-proBNP`, `β-hCG`, `PaO2`, `mg/m2`, `pg/mL`...) và hành chính.
  3. Phân tầng đều đúng 8 nhóm nhu cầu đời sống hàng ngày (30 ứng viên/nhóm = 240 ứng viên; đảm bảo ~25–30% từ 22 bài Home Care + ~70–75% từ 43 PDF phổ biến).
  4. Dùng Model A (Google AI Studio `gemini-3.5-flash-lite`) sinh câu hỏi 100% theo vai NGƯỜI BỆNH / NGƯỜI NHÀ tuyến cơ sở.
  5. Xuất `data/benchmark/clinical_retrieval_240_candidates.json` để kiểm định qua `evaluation/validate_benchmark_2model.py` (GPT-OSS 120B + Qwen 3.8 27B + Code Citation Gate).
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_DIR, DATA_DIR, TIER3_CHUNKS_JSON

DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_OUT = BENCHMARK_DIR / "clinical_retrieval_240_candidates.json"
DEFAULT_CHECKPOINT = BENCHMARK_DIR / ".gen_candidates_240_checkpoint.jsonl"

# 8 nhóm nhu cầu sức khỏe đời sống tuyến cơ sở (30 x 8 = 240 ứng viên -> ~200-220 Gold)
SPECIALTY_QUOTAS: Dict[str, int] = {
    "1_Ho_hap_Cam_cum_TMH": 30,
    "2_Sot_Truyen_nhiem_Cong_dong": 30,
    "3_Tieu_hoa_Dinh_duong": 30,
    "4_Tim_mach_Noi_tiet_Chuyen_hoa": 30,
    "5_Nhi_khoa_Cham_soc_tre": 30,
    "6_Da_lieu_Di_ung_Mat_RHM": 30,
    "7_Co_xuong_khop_Than_kinh_Giac_ngu": 30,
    "8_So_cuu_San_phu_khoa_An_toan_thuoc": 30,
}

SPECIALTY_GROUP_LABELS: Dict[str, str] = {
    "1_Ho_hap_Cam_cum_TMH": "Hô hấp – Cảm cúm – Tai Mũi Họng",
    "2_Sot_Truyen_nhiem_Cong_dong": "Sốt – Bệnh truyền nhiễm cộng đồng",
    "3_Tieu_hoa_Dinh_duong": "Tiêu hóa – Dinh dưỡng",
    "4_Tim_mach_Noi_tiet_Chuyen_hoa": "Tim mạch – Nội tiết – Chuyển hóa (ngoại trú)",
    "5_Nhi_khoa_Cham_soc_tre": "Nhi khoa – Chăm sóc trẻ em",
    "6_Da_lieu_Di_ung_Mat_RHM": "Da liễu – Dị ứng – Mắt – Răng Hàm Mặt",
    "7_Co_xuong_khop_Than_kinh_Giac_ngu": "Cơ xương khớp – Thần kinh – Giấc ngủ",
    "8_So_cuu_San_phu_khoa_An_toan_thuoc": "Sơ cứu – Sản phụ khoa thường gặp – An toàn thuốc uống",
}

# Bộ lọc CẤM tuyệt đối chunk nội viện / tiêm truyền / hóa trị / xét nghiệm sinh hóa sâu / hành chính
BANNED_INPATIENT_OR_LAB_RE = re.compile(
    r"("
    r"truyền\s+tĩnh\s+mạch|tiêm\s+tĩnh\s+mạch|tiêm\s+bắp|tiêm\s+dưới\s+da|tiêm\s+truyền|đường\s+tĩnh\s+mạch|"
    r"hoàn\s+nguyên|pha\s+loãng|nước\s+cất\s+pha\s+tiêm|dung\s+môi\s+NaCl|"
    r"hóa\s+trị|xạ\s+trị|phác\s+đồ\s+(?:CAV|mFOLFOX|DAA|ARV)|"
    r"\bICU\b|thở\s+máy|lọc\s+máu|ghép\s+gan|phẫu\s+thuật|nội\s+soi\s+can\s+thiệp|đặt\s+thông\s+tiểu|"
    r"lồng\s+ấp|chiếu\s+đèn|thay\s+máu|chuyển\s+nhịp|siêu\s+âm\s+tim\s+qua\s+thực\s+quản|bít\s+tiểu\s+nhĩ|"
    r"mg/m2|mg/m²|pg/mL|mIU/ml|µmol|PaO2|FiO2|NT-proBNP|β-hCG|Carpenter-Coustan|Sarnat|"
    r"\bMACS\b|\bGMFCS\b|\bPDOC\b|\bFAT\b|mức\s+độ\s+bằng\s+chứng|Good\s+Practice\s+Point|"
    r"nứt\s+đốt\s+sống|não\s+úng\s+thủy|bại\s+não|chấn\s+thương\s+sọ\s+não|vật\s+lý\s+trị\s+liệu|hoạt\s+động\s+trị\s+liệu|"
    r"y\s+học\s+hạt\s+nhân|đồng\s+vị\s+phóng\s+xạ|thuốc\s+cản\s+quang|điện\s+não\s+đồ|\bEEG\b|PIP|PEEP"
    r")",
    re.IGNORECASE,
)


def map_specialty_to_group(specialty: str, filename: str = "") -> str:
    s = (specialty or "").lower()
    fn = (filename or "").lower()
    if any(k in fn for k in ["so_cuu", "ngo-doc", "rắn", "dau_bung_kinh", "sản", "san_phu", "kháng-sinh", "dược-lâm-sàng"]) or any(
        k in s for k in ["sản phụ khoa", "sản huế", "dược lâm sàng", "kháng sinh", "chống độc", "cấp cứu"]
    ):
        return "8_So_cuu_San_phu_khoa_An_toan_thuoc"
    if any(k in fn for k in ["nhi", "tre_em", "tre_so_sinh", "tiem_chung", "tay_chan_mieng", "tieu-chay-o-tre", "suy_dinh_duong"]) or "nhi khoa" in s:
        return "5_Nhi_khoa_Cham_soc_tre"
    if any(k in fn for k in ["cam_lanh", "viem_hong", "viem_mui", "ho_cap", "ho_hap", "viem_phoi", "copd", "hen", "tmh"]) or any(
        k in s for k in ["hô hấp", "tai mũi họng"]
    ):
        return "1_Ho_hap_Cam_cum_TMH"
    if any(k in fn for k in ["sot_", "dengue", "lao", "viem-gan", "truyen-nhiem", "covid"]) or any(
        k in s for k in ["truyền nhiễm", "gan mật", "lao"]
    ):
        return "2_Sot_Truyen_nhiem_Cong_dong"
    if any(k in fn for k in ["tieu_chay", "dau_da_day", "tao_bon"]) or any(k in s for k in ["tiêu hóa"]):
        return "3_Tieu_hoa_Dinh_duong"
    if any(k in fn for k in ["huyet_ap", "tha", "suy_tim", "dai_thao_duong", "noi_tiet", "than", "tiet_nieu"]) or any(
        k in s for k in ["tim mạch", "nội tiết", "chuyển hóa", "thận", "tiết niệu"]
    ):
        return "4_Tim_mach_Noi_tiet_Chuyen_hoa"
    if any(k in fn for k in ["me_day", "da-lieu", "da_day_sung", "di_ung", "mat", "rhm", "nhiet_mieng"]) or any(
        k in s for k in ["da liễu", "dị ứng", "miễn dịch", "nhãn khoa", "răng hàm mặt"]
    ):
        return "6_Da_lieu_Di_ung_Mat_RHM"
    return "7_Co_xuong_khop_Than_kinh_Giac_ngu"


def load_excluded_fingerprints() -> Tuple[Set[str], Set[str]]:
    """Loại trừ mọi chunk_id & đoạn trích trong model.json cũ để đảm bảo 0% leakage."""
    excluded_ids: Set[str] = set()
    excluded_snippets: Set[str] = set()
    model_bench = BENCHMARK_DIR / "model.json"
    if model_bench.exists():
        with open(model_bench, "r", encoding="utf-8") as f:
            for item in json.load(f):
                for cid in item.get("ground_truth_chunk_ids", []):
                    excluded_ids.add(cid)
                for p in item.get("ground_truth_passages", []):
                    q = re.sub(r"\s+", " ", (p.get("verbatim_supporting_quote") or "").strip().lower())
                    if len(q) >= 35:
                        excluded_snippets.add(q[:80])
    return excluded_ids, excluded_snippets


def score_primary_care_chunk(ch: Dict[str, Any]) -> Tuple[float, str]:
    """Chấm điểm mức độ phù hợp tuyến cơ sở / người bệnh đời thường; CẤM tuyệt đối chunk nội viện."""
    if ch.get("prescription_regimen_restricted", False):
        return -1.0, "restricted"

    content = ch.get("content", "")
    fn = ch.get("filename", "").lower()
    low = content.lower()
    is_home_care = fn.startswith("home_care_")

    if not is_home_care and (len(content) < 260 or len(content) > 2200):
        return -1.0, "skip"
    if len(content) < 160:
        return -1.0, "skip"
    if content[0].islower():
        return -0.5, "skip"
    if BANNED_INPATIENT_OR_LAB_RE.search(content) or BANNED_INPATIENT_OR_LAB_RE.search(fn):
        return -1.0, "banned_inpatient"

    score = 0.0
    if is_home_care:
        score += 6.0  # Ưu tiên mạnh 22 bài chăm sóc ban đầu chuẩn BYT/WHO/NHS

    has_symptoms = any(k in low for k in ["triệu chứng", "biểu hiện", "dấu hiệu", "nhận biết", "đau", "sốt", "ho", "ngứa", "tiêu chảy"])
    has_redflag = any(k in low for k in ["dấu hiệu cảnh báo", "dấu hiệu nguy hiểm", "đi khám ngay", "cấp cứu", "115", "nhập viện ngay"])
    has_care_prevent = any(k in low for k in ["tại nhà", "chăm sóc", "phòng bệnh", "phòng ngừa", "chế độ ăn", "lối sống", "uống nhiều nước", "nghỉ ngơi"])
    has_drug_safety = any(k in low for k in ["chống chỉ định", "thận trọng", "tác dụng phụ", "không nên dùng", "tuyệt đối không", "tương tác", "paracetamol", "oresol"])

    if has_redflag:
        score += 2.5
    if has_care_prevent:
        score += 2.5
    if has_drug_safety:
        score += 2.0
    if has_symptoms:
        score += 1.5

    if is_home_care:
        bucket = "home_care"
    elif has_redflag:
        bucket = "red_flag"
    elif has_care_prevent:
        bucket = "home_care_pdf"
    elif has_drug_safety:
        bucket = "drug_safety"
    else:
        bucket = "symptom_info"
    return score, bucket


def sample_stratified_chunks(seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    with open(TIER3_CHUNKS_JSON, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    excluded_ids, excluded_snippets = load_excluded_fingerprints()
    by_group: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)

    for ch in chunks:
        if ch["chunk_id"] in excluded_ids:
            continue
        norm_c = re.sub(r"\s+", " ", ch.get("content", "").lower())
        if any(sn in norm_c for sn in excluded_snippets if len(sn) >= 50):
            continue
        sc, bucket = score_primary_care_chunk(ch)
        if sc < 2.0:
            continue
        grp = map_specialty_to_group(ch.get("specialty", ""), ch.get("filename", ""))
        by_group[grp].append((sc, bucket, ch))

    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()

    for grp, quota in SPECIALTY_QUOTAS.items():
        pool = by_group[grp]
        by_file: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)
        for item in pool:
            by_file[item[2]["filename"]].append(item)
        for fn in by_file:
            by_file[fn].sort(key=lambda x: (x[0] + rng.uniform(0, 0.6)), reverse=True)

        # Ưu tiên lấy trước các file home_care_* trong nhóm (tối đa ~35% nhóm) rồi round-robin các PDF phổ biến
        home_keys = sorted(fn for fn in by_file if fn.startswith("home_care_"))
        pdf_keys = [fn for fn in by_file if not fn.startswith("home_care_")]
        rng.shuffle(pdf_keys)
        file_keys = home_keys + pdf_keys

        picked_for_grp: List[Dict[str, Any]] = []
        idx_per_file = {fn: 0 for fn in file_keys}
        while len(picked_for_grp) < quota:
            progressed = False
            for fn in file_keys:
                if len(picked_for_grp) >= quota:
                    break
                lst = by_file[fn]
                pos = idx_per_file[fn]
                while pos < len(lst) and lst[pos][2]["chunk_id"] in used_ids:
                    pos += 1
                if pos < len(lst):
                    sc, bucket, ch = lst[pos]
                    idx_per_file[fn] = pos + 1
                    used_ids.add(ch["chunk_id"])
                    picked_for_grp.append({
                        "specialty_group": grp,
                        "specialty_group_label": SPECIALTY_GROUP_LABELS[grp],
                        "chunk_bucket": bucket,
                        "chunk": ch,
                    })
                    progressed = True
            if not progressed:
                break
        selected.extend(picked_for_grp)

    return selected


GEN_SYSTEM = """Bạn là chuyên gia y học gia đình Việt Nam đang biên soạn bộ câu hỏi đánh giá cho trợ lý AI phân loại triệu chứng & chăm sóc sức khỏe ban đầu (HealthTriage AI — tuyến cơ sở).
Từ ĐOẠN TÀI LIỆU Y KHOA GỐC được cung cấp, hãy tạo ĐÚNG 1 câu hỏi theo góc nhìn **NGƯỜI BỆNH hoặc NGƯỜI NHÀ** hỏi trong đời sống hàng ngày.

QUY TẮC BẮT BUỘC:
1. 100% đóng vai **người bệnh / người nhà** hỏi tự nhiên, dễ hiểu bằng tiếng Việt đời thường (VD: "Con em bị sốt xuất huyết ngày thứ 4 đã hạ sốt thì cần theo dõi dấu hiệu nguy hiểm nào để đưa đi viện ngay?", "Người bị đau dạ dày có nên tự uống Ibuprofen giảm đau không?", "Cách pha Oresol đúng tỷ lệ tại nhà khi bị tiêu chảy là như thế nào?").
2. **TUYỆT ĐỐI KHÔNG** đóng vai bác sĩ hỏi phác đồ nội viện, liều tiêm/truyền tĩnh mạch, hóa trị, ICU, hay hỏi ngưỡng xét nghiệm sinh hóa phức tạp mà người dân không tự làm được.
3. Câu hỏi PHẢI trả lời được 100% CHỈ từ đoạn tài liệu gốc này (tự đủ ngữ cảnh, nêu rõ tên bệnh/triệu chứng/thuốc để không mơ hồ).
4. `verbatim_supporting_quote` PHẢI copy NGUYÊN VĂN 1 câu hoặc cụm then chốt có thật trong đoạn tài liệu gốc (không sửa số liệu).

Trả về DUY NHẤT JSON hợp lệ:
{
  "query": "Câu hỏi tự nhiên của người bệnh / người nhà bằng tiếng Việt",
  "category": "chăm sóc tại nhà và phòng bệnh" | "dấu hiệu cảnh báo cần đi viện" | "triệu chứng và nhận biết" | "an toàn thuốc và chống chỉ định",
  "risk_level": "cao" | "trung bình" | "thấp",
  "difficulty": "dễ" | "trung bình" | "khó",
  "ground_truth_answer": "Câu trả lời chính xác, rõ ràng, dễ hiểu cho người bệnh, 100% bám tài liệu gốc",
  "required_answer_elements": ["ý chốt 1", "ý chốt 2"],
  "verbatim_supporting_quote": "Trích dẫn nguyên văn từ đoạn tài liệu gốc"
}"""


def _extract_json(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_generator_api(api_key: str, base_url: str, model: str, user_prompt: str, retries: int = 8) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.25,
        "max_tokens": 1600,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(base_url, headers=headers, json=payload, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(60.0, 5.0 * attempt)
                print(f"  [Retry {attempt}/{retries}] HTTP {r.status_code}, chờ {wait:.0f}s...", flush=True)
                time.sleep(wait)
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return _extract_json(content)
        except Exception as e:
            last_err = str(e)
            time.sleep(min(25.0, 3.0 * attempt))
    raise RuntimeError(f"Generator API failed: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 240 Patient-Facing Primary Care Retrieval benchmark candidates")
    parser.add_argument("--base-url", type=str, default=DEFAULT_GEMINI_URL)
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ sinh N câu đầu để test")
    parser.add_argument("--delay", type=float, default=4.2, help="Giây nghỉ giữa các request (Google Free ~15 RPM)")
    parser.add_argument("--reset", action="store_true", help="Xóa checkpoint cũ và sinh lại từ đầu")
    args = parser.parse_args()

    url_low = args.base_url.lower()
    if "generativelanguage.googleapis.com" in url_low:
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    elif "groq.com" in url_low:
        api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    else:
        api_key = (os.getenv("OPENROUTER_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY (hoặc API key tương ứng) trong .env!")

    if args.reset and DEFAULT_CHECKPOINT.exists():
        DEFAULT_CHECKPOINT.unlink()

    selected = sample_stratified_chunks(seed=2026)
    home_cnt = sum(1 for s in selected if s["chunk_bucket"] == "home_care")
    print(f"Đã lấy mẫu phân tầng {len(selected)} chunks Primary Care sạch (trong đó {home_cnt} chunks từ 22 bài Home Care):", flush=True)
    grp_cnt = collections.Counter(s["specialty_group"] for s in selected)
    for g, cnt in sorted(grp_cnt.items()):
        print(f"  - {g}: {cnt} chunks", flush=True)

    done: Dict[str, Dict[str, Any]] = {}
    if DEFAULT_CHECKPOINT.exists():
        with open(DEFAULT_CHECKPOINT, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["case_id"]] = rec

    target = selected[:args.limit] if args.limit else selected
    print(f"\n=== Generating {len(target)} Patient-Facing Candidates (Model A: {args.model} | Resumed: {len(done)}) ===", flush=True)

    with open(DEFAULT_CHECKPOINT, "a", encoding="utf-8") as ck_f:
        for i, item in enumerate(target, start=1):
            cid = f"PC-{i:03d}"
            if cid in done:
                continue
            ch = item["chunk"]
            user_prompt = (
                f"NHÓM NHU CẦU ĐỜI SỐNG: {item['specialty_group_label']}\n"
                f"TÀI LIỆU NGUỒN: {ch['filename']} (Trang {ch['page_range']})\n"
                f"TIÊU ĐỀ MỤC: {ch['context_header']}\n\n"
                f"ĐOẠN TÀI LIỆU GỐC:\n{ch['content']}\n\n"
                "Hãy tạo ĐÚNG 1 câu hỏi tự nhiên theo vai NGƯỜI BỆNH hoặc NGƯỜI NHÀ tuyến cơ sở + đáp án chuẩn bám sát đoạn tài liệu trên."
            )
            gen = call_generator_api(api_key, args.base_url, args.model, user_prompt)
            rec = {
                "case_id": cid,
                "specialty_group": item["specialty_group"],
                "specialty_group_label": item["specialty_group_label"],
                "specialty": ch.get("specialty", ""),
                "source_tier": "home_care" if item["chunk_bucket"] == "home_care" else "clinical_pdf_patient_safe",
                "has_markdown_table": "| ---" in ch.get("content", ""),
                "query": gen["query"],
                "category": gen.get("category", "chăm sóc tại nhà và phòng bệnh"),
                "risk_level": gen.get("risk_level", "trung bình"),
                "difficulty": gen.get("difficulty", "trung bình"),
                "ground_truth_answer": gen["ground_truth_answer"],
                "required_answer_elements": gen.get("required_answer_elements", []),
                "source_document_ids": [ch["filename"]],
                "ground_truth_chunk_ids": [ch["chunk_id"]],
                "ground_truth_passages": [
                    {
                        "source_id": ch["filename"],
                        "section_or_page": f"{ch.get('section_title', '')} (Trang {ch.get('page_range', '')})".strip(),
                        "verbatim_supporting_quote": gen.get("verbatim_supporting_quote", ""),
                    }
                ],
            }
            done[cid] = rec
            ck_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ck_f.flush()
            print(f"[{i:03d}/{len(target):03d}] {cid} ({item['specialty_group'][:18]:18s}) | {rec['query'][:75]}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)

    ordered = [done[f"PC-{i:03d}"] for i in range(1, len(target) + 1) if f"PC-{i:03d}" in done]
    with open(DEFAULT_OUT, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu {len(ordered)} ứng viên Patient-Facing tại: {DEFAULT_OUT}")


if __name__ == "__main__":
    main()

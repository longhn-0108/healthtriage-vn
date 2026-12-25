import os
from pathlib import Path
from typing import Dict, Any

# Thư mục gốc của dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Tự động nạp biến môi trường từ file .env (nếu có)
_ENV_FILE = PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    with open(_ENV_FILE, "r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU 5 TẦNG & KHO VECTOR (data/, vectorstore/, models/)
# ==============================================================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHUNKS_DIR = DATA_DIR / "chunks"
BENCHMARK_DIR = DATA_DIR / "benchmark"

DOCS_PDF_DIR = RAW_DATA_DIR / "clinical_pdfs"
FORMULARY_PDF_PATH = RAW_DATA_DIR / "duoc-thu-quoc-gia-viet-nam-2018.pdf"

# Đường dẫn chi tiết 5 Tầng Dữ liệu đã xử lý & kiểm định
TIER1_DAV_OTC_JSON = RAW_DATA_DIR / "dav_otc" / "dav_otc_registry.json"
TIER1_DAV_OTC_CSV = RAW_DATA_DIR / "dav_otc" / "dav_otc_registry.csv"
TIER1_CIRCULAR07_MAP_JSON = RAW_DATA_DIR / "dav_otc" / "otc_ingredients_mapping.json"

TIER2_FORMULARY_JSON = CHUNKS_DIR / "tier2_formulary_monographs.json"
TIER2_GUARDRAIL_CSV = PROCESSED_DATA_DIR / "formulary" / "otc_vs_etc_master_guardrail.csv"

TIER3_CATALOG_CSV = PROCESSED_DATA_DIR / "clinical_kb" / "clinical_documents_catalog.csv"
TIER3_CHUNKS_JSON = CHUNKS_DIR / "tier3_clinical_knowledge_chunks.json"
TIER3_TOPIC_INDEX_JSON = PROCESSED_DATA_DIR / "clinical_kb" / "tier3_specialty_topic_index.json"

TIER4_OPQRST_BANK_JSON = PROCESSED_DATA_DIR / "triage" / "tier4_opqrst_triage_question_bank.json"
TIER4_RISK_MATRIX_JSON = PROCESSED_DATA_DIR / "triage" / "tier4_4level_risk_criteria.json"
TIER4_REFERRAL_CSV = PROCESSED_DATA_DIR / "triage" / "tier4_specialty_referral_matrix.csv"

TIER5_RED_FLAG_JSON = PROCESSED_DATA_DIR / "guardrails" / "tier5_red_flag_emergency_rules.json"
TIER5_RED_FLAG_CSV = PROCESSED_DATA_DIR / "guardrails" / "tier5_red_flag_summary.csv"
DISCLAIMERS_JSON = PROCESSED_DATA_DIR / "guardrails" / "disclaimer_and_policy_templates.json"
SYSTEM_PROMPTS_JSON = PROCESSED_DATA_DIR / "guardrails" / "system_prompts_and_clinical_style.json"

BENCHMARK_MODEL_JSON = BENCHMARK_DIR / "model.json"

# Kho lưu trữ Vector & BM25 Local
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
MODELS_DIR = PROJECT_ROOT / "models"

# ==============================================================================
# 2. CẤU HÌNH MÔ HÌNH THEO ĐÚNG KIẾN TRÚC DỰ ÁN
#    Embedding retriever:
#      ├── Baseline : intfloat/multilingual-e5-base (hoặc bản đã Fine-tune)
#      └── Candidate: BAAI/bge-m3
#    Reranker:
#      └── BAAI/bge-reranker-v2-m3
#    LLM generator:
#      └── Local / Prompt-Grounded: Qwen/Qwen2.5-7B-Instruct (Ollama qwen2.5:7b, không fine-tune QLoRA)
# ==============================================================================
EMBEDDING_MODELS_CONFIG: Dict[str, Dict[str, Any]] = {
    "bge_m3": {
        "model_name": "BAAI/bge-m3",
        "passage_prefix": "",
        "query_prefix": "",
        "batch_size": 16,
        "max_seq_length": 1024,
        "vectorstore_subdir": VECTORSTORE_DIR / "bge_m3",
    },
    "e5_base": {
        "model_name": "intfloat/multilingual-e5-base",
        "passage_prefix": "passage: ",
        "query_prefix": "query: ",
        "batch_size": 32,
        "max_seq_length": 512,
        "vectorstore_subdir": VECTORSTORE_DIR / "e5_base",
    },
}

# Cấu hình mặc định duy nhất của dự án (BAAI/bge-m3 gốc, đã chốt từ Phase 2)
DEFAULT_EMBEDDING_KEY = "bge_m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# Cấu hình LLM Generator mặc định duy nhất (Qwen2.5-7B-Instruct — Prompt-Grounded, không fine-tune)
LLM_HF_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LLM_OLLAMA_MODEL_NAME = "qwen2.5:7b"
LLM_OLLAMA_BASE_URL = os.getenv("LLM_OLLAMA_BASE_URL", "http://localhost:11434")

# Tham số Hybrid Search & Reranking mặc định (đồng bộ với SPEC.md)
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
DEFAULT_CANDIDATE_POOL = int(os.getenv("RAG_CANDIDATE_POOL", "40"))
DEFAULT_RERANK_TOP_N = int(os.getenv("RAG_RERANK_TOP_N", "8"))
DENSE_WEIGHT = float(os.getenv("RAG_DENSE_WEIGHT", "0.65"))
BM25_WEIGHT = float(os.getenv("RAG_BM25_WEIGHT", "0.35"))
RRF_K = int(os.getenv("RAG_RRF_K", "60"))

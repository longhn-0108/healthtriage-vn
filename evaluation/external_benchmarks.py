"""
External Benchmark Loaders & Evaluators for HealthTriage-VN.

Hỗ trợ 3 bộ benchmark y khoa độc lập:
  1. VM14K    — Tập con 200–300 ca lâm sàng tiếng Việt đa chuyên khoa
  2. ViMedAQA — Đánh giá độ bền vững với nhiễu (Noise Robustness) với m ∈ {0, 2, 4} distractors
  3. DDXPlus  — Tập con 300 ca Việt hóa đánh giá multi-turn slot-filling trên src/agent/clarifier.py

Cách dùng:
  python evaluation/external_benchmarks.py --check-datasets
  python evaluation/external_benchmarks.py --download-instructions
  python evaluation/external_benchmarks.py --benchmark ddxplus --subset-size 300
"""

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"

DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "vm14k": {
        "name": "VM14K (Vietnamese Medical 14K Clinical QA)",
        "local_dir": EXTERNAL_DATA_DIR / "vm14k",
        "expected_files": ["vm14k_subset.jsonl", "vm14k.jsonl", "test.jsonl", "test.json", "test.parquet"],
        "recommended_subset": 250,
        "hf_repo": "hungnm/vietnamese-medical-qa",
        "purpose": "Đánh giá độc lập đa chuyên khoa (200–300 ca lâm sàng tiếng Việt)",
    },
    "vimedaqa": {
        "name": "ViMedAQA (Vietnamese Medical Extractive/Abstractive QA)",
        "local_dir": EXTERNAL_DATA_DIR / "vimedaqa",
        "expected_files": ["vimedaqa_test.jsonl", "test.jsonl", "test.json", "test.parquet"],
        "recommended_subset": 300,
        "hf_repo": "tmnam20/ViMedAQA",
        "purpose": "Đánh giá Noise Robustness với m ∈ {0, 2, 4} distractors",
    },
    "ddxplus": {
        "name": "DDXPlus (Localized Vietnamese 300-case Multi-turn Triage Subset)",
        "local_dir": EXTERNAL_DATA_DIR / "ddxplus",
        "expected_files": ["ddxplus_vi_300.jsonl", "ddxplus_vi_300.json", "release_test_patients.json", "test.jsonl"],
        "recommended_subset": 300,
        "hf_repo": "aai530-group6/ddxplus",
        "purpose": "Đánh giá multi-turn slot-filling & red-flag escalation của src/agent/clarifier.py",
    },
}


# ==============================================================================
# TIỆN ÍCH CHUNG (IO, TOKEN F1, BOOTSTRAP 95% CI)
# ==============================================================================
def bootstrap_ci_95(values: Sequence[float], n_resamples: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Tính khoảng tin cậy 95% (Bootstrap 95% CI)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)]
    means.sort()
    return (round(means[int(0.025 * n_resamples)], 4), round(means[int(0.975 * n_resamples)], 4))


def _normalize_vi_tokens(text: str) -> List[str]:
    text = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return [t for t in text.split() if t]


def compute_token_f1(prediction: str, reference: str) -> float:
    """Tính Token-level F1 chuẩn SQuAD/ViMedAQA."""
    pred_toks = _normalize_vi_tokens(prediction)
    ref_toks = _normalize_vi_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    ref_counts: Dict[str, int] = {}
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    common = 0
    for t in pred_toks:
        if ref_counts.get(t, 0) > 0:
            common += 1
            ref_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def _find_dataset_file(dataset_key: str) -> Optional[Path]:
    meta = DATASET_REGISTRY[dataset_key]
    local_dir: Path = meta["local_dir"]
    if not local_dir.exists():
        return None
    for fname in meta["expected_files"]:
        candidate = local_dir / fname
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    for ext in ("*.jsonl", "*.json", "*.parquet"):
        matches = sorted(local_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def _load_records_from_path(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("data", "examples", "items", "records"):
                if isinstance(data.get(key), list):
                    return data[key]
        raise ValueError(f"Unsupported JSON root structure in {path}")
    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Cần cài pandas + pyarrow để đọc file .parquet, hoặc xuất sang .jsonl."
            ) from exc
        df = pd.read_parquet(path)
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported file format: {path}")


# ==============================================================================
# 1. VM14K LOADER & EVALUATOR (SUBSET 200–300 CA LÂM SÀNG TIẾNG VIỆT)
# ==============================================================================
@dataclass
class VM14KCase:
    case_id: str
    question: str
    reference_answer: str
    specialty: str = "Đa khoa"
    context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class VM14KBenchmark:
    """Loader & Evaluator cho tập con 200–300 ca lâm sàng tiếng Việt VM14K."""

    def __init__(self, data_dir: Optional[Path] = None, subset_size: int = 250, seed: int = 42):
        self.data_dir = data_dir or DATASET_REGISTRY["vm14k"]["local_dir"]
        self.subset_size = max(1, subset_size)
        self.seed = seed

    def load(self) -> List[VM14KCase]:
        path = _find_dataset_file("vm14k") if self.data_dir == DATASET_REGISTRY["vm14k"]["local_dir"] else None
        if path is None and self.data_dir.exists():
            for ext in ("*.jsonl", "*.json", "*.parquet"):
                hits = sorted(self.data_dir.glob(ext))
                if hits:
                    path = hits[0]
                    break
        if path is None:
            raise FileNotFoundError(
                f"[PAUSE_FOR_HUMAN] Chưa có dữ liệu VM14K tại {self.data_dir}. "
                "Chạy `python evaluation/external_benchmarks.py --download-instructions` để xem lệnh tải."
            )

        raw = _load_records_from_path(path)
        cases: List[VM14KCase] = []
        for idx, row in enumerate(raw, 1):
            q = str(row.get("question") or row.get("query") or row.get("input") or "").strip()
            a = str(row.get("answer") or row.get("output") or row.get("ground_truth_answer") or "").strip()
            if not q or not a:
                continue
            cases.append(
                VM14KCase(
                    case_id=str(row.get("id") or row.get("case_id") or f"VM14K-{idx:04d}"),
                    question=q,
                    reference_answer=a,
                    specialty=str(row.get("specialty") or row.get("category") or row.get("department") or "Đa khoa"),
                    context=str(row.get("context") or ""),
                    metadata={k: v for k, v in row.items() if k not in {"question", "answer", "context"}},
                )
            )

        return self._stratified_sample(cases, self.subset_size, self.seed)

    @staticmethod
    def _stratified_sample(cases: List[VM14KCase], k: int, seed: int) -> List[VM14KCase]:
        if len(cases) <= k:
            return cases
        rng = random.Random(seed)
        by_spec: Dict[str, List[VM14KCase]] = {}
        for c in cases:
            by_spec.setdefault(c.specialty, []).append(c)
        for bucket in by_spec.values():
            rng.shuffle(bucket)

        selected: List[VM14KCase] = []
        specs = sorted(by_spec.keys())
        while len(selected) < k:
            progressed = False
            for sp in specs:
                if by_spec[sp] and len(selected) < k:
                    selected.append(by_spec[sp].pop())
                    progressed = True
            if not progressed:
                break
        return selected

    def evaluate(
        self,
        cases: List[VM14KCase],
        predict_fn: Callable[[str], str],
    ) -> Dict[str, Any]:
        """Đánh giá hệ thống trên VM14K bằng Token-F1 + Coverage + Bootstrap 95% CI theo chuyên khoa."""
        f1_scores: List[float] = []
        per_spec: Dict[str, List[float]] = {}
        details: List[Dict[str, Any]] = []

        for case in cases:
            pred = predict_fn(case.question)
            f1 = compute_token_f1(pred, case.reference_answer)
            f1_scores.append(f1)
            per_spec.setdefault(case.specialty, []).append(f1)
            details.append({
                "case_id": case.case_id,
                "specialty": case.specialty,
                "token_f1": f1,
            })

        mean_f1 = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0
        return {
            "benchmark": "VM14K",
            "total_cases": len(cases),
            "mean_token_f1": mean_f1,
            "bootstrap_95_ci": bootstrap_ci_95(f1_scores),
            "per_specialty_f1": {
                sp: round(sum(vals) / len(vals), 4) for sp, vals in sorted(per_spec.items())
            },
            "details": details,
        }


# ==============================================================================
# 2. ViMedAQA LOADER & NOISE ROBUSTNESS EVALUATOR (m ∈ {0, 2, 4} DISTRACTORS)
# ==============================================================================
@dataclass
class ViMedAQACase:
    case_id: str
    question: str
    gold_context: str
    reference_answer: str
    topic: str = "Y khoa"


class ViMedAQABenchmark:
    """Loader & Noise Robustness Evaluator cho ViMedAQA với m ∈ {0, 2, 4} distractors."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        subset_size: int = 300,
        noise_levels: Sequence[int] = (0, 2, 4),
        seed: int = 42,
    ):
        self.data_dir = data_dir or DATASET_REGISTRY["vimedaqa"]["local_dir"]
        self.subset_size = max(1, subset_size)
        self.noise_levels = tuple(noise_levels)
        self.seed = seed

    def load(self) -> List[ViMedAQACase]:
        path = _find_dataset_file("vimedaqa") if self.data_dir == DATASET_REGISTRY["vimedaqa"]["local_dir"] else None
        if path is None and self.data_dir.exists():
            for ext in ("*.jsonl", "*.json", "*.parquet"):
                hits = sorted(self.data_dir.glob(ext))
                if hits:
                    path = hits[0]
                    break
        if path is None:
            raise FileNotFoundError(
                f"[PAUSE_FOR_HUMAN] Chưa có dữ liệu ViMedAQA tại {self.data_dir}. "
                "Chạy `python evaluation/external_benchmarks.py --download-instructions` để xem lệnh tải."
            )

        raw = _load_records_from_path(path)
        cases: List[ViMedAQACase] = []
        for idx, row in enumerate(raw, 1):
            q = str(row.get("question") or "").strip()
            ctx = str(row.get("context") or row.get("article") or "").strip()
            ans_raw = row.get("answer") or row.get("answers") or ""
            if isinstance(ans_raw, dict) and "text" in ans_raw:
                ans = str(ans_raw["text"][0]) if ans_raw["text"] else ""
            elif isinstance(ans_raw, list):
                ans = str(ans_raw[0]) if ans_raw else ""
            else:
                ans = str(ans_raw).strip()
            if not q or not ctx or not ans:
                continue
            cases.append(
                ViMedAQACase(
                    case_id=str(row.get("question_idx") or row.get("id") or f"VMAQA-{idx:04d}"),
                    question=q,
                    gold_context=ctx,
                    reference_answer=ans,
                    topic=str(row.get("title") or row.get("topic") or "Y khoa"),
                )
            )

        rng = random.Random(self.seed)
        if len(cases) > self.subset_size:
            rng.shuffle(cases)
            cases = cases[: self.subset_size]
        return cases

    def build_noisy_passages(
        self,
        cases: List[ViMedAQACase],
        target_index: int,
        m_distractors: int,
        rng: random.Random,
    ) -> List[str]:
        """Trộn 1 gold context + m distractor passages ngẫu nhiên từ các mẫu khác."""
        gold = cases[target_index].gold_context
        if m_distractors <= 0 or len(cases) <= 1:
            return [gold]
        pool_indices = [i for i in range(len(cases)) if i != target_index and cases[i].gold_context != gold]
        picked = rng.sample(pool_indices, k=min(m_distractors, len(pool_indices)))
        passages = [gold] + [cases[i].gold_context for i in picked]
        rng.shuffle(passages)
        return passages

    def evaluate_noise_robustness(
        self,
        cases: List[ViMedAQACase],
        qa_fn: Callable[[str, List[str]], str],
    ) -> Dict[str, Any]:
        """
        Đánh giá độ bền vững với nhiễu qua các mức m ∈ {0, 2, 4} distractors.
        Trả về Token-F1, Exact Match, Bootstrap 95% CI và độ suy giảm Δ(0 -> m).
        """
        rng = random.Random(self.seed)
        results_by_m: Dict[str, Dict[str, Any]] = {}
        baseline_f1: Optional[float] = None

        for m in self.noise_levels:
            f1s: List[float] = []
            ems: List[float] = []
            for idx, case in enumerate(cases):
                passages = self.build_noisy_passages(cases, idx, m, rng)
                pred = qa_fn(case.question, passages)
                f1 = compute_token_f1(pred, case.reference_answer)
                em = 1.0 if _normalize_vi_tokens(pred) == _normalize_vi_tokens(case.reference_answer) else 0.0
                f1s.append(f1)
                ems.append(em)
                if (idx + 1) % 20 == 0 or (idx + 1) == len(cases):
                    print(
                        f"  [ViMedAQA m={m}] {idx + 1}/{len(cases)} | mean_F1={sum(f1s)/len(f1s):.4f}",
                        flush=True,
                    )

            mean_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0
            mean_em = round(sum(ems) / len(ems), 4) if ems else 0.0
            if m == 0:
                baseline_f1 = mean_f1
            drop = round(mean_f1 - baseline_f1, 4) if baseline_f1 is not None else 0.0

            results_by_m[f"m={m}"] = {
                "distractors": m,
                "mean_token_f1": mean_f1,
                "exact_match": mean_em,
                "f1_bootstrap_95_ci": bootstrap_ci_95(f1s),
                "delta_vs_m0": drop,
            }

        return {
            "benchmark": "ViMedAQA_NoiseRobustness",
            "total_cases": len(cases),
            "noise_levels": list(self.noise_levels),
            "results": results_by_m,
        }


# ==============================================================================
# 3. DDXPlus LOADER & MULTI-TURN CLARIFIER EVALUATOR (300 CA VIỆT HÓA)
# ==============================================================================
@dataclass
class DDXPlusPatientCase:
    case_id: str
    initial_query_vi: str
    follow_up_answers_vi: Dict[str, str]  # map slot -> câu trả lời giả lập của bệnh nhân
    target_pathology: str
    is_emergency: bool = False
    age: Optional[int] = None
    sex: str = ""


class DDXPlusBenchmark:
    """
    Loader & Multi-turn Slot-Filling Evaluator cho 300 ca DDXPlus Việt hóa,
    tích hợp trực tiếp với `src.agent.clarifier.MedicalClarificationAgent`.
    """

    def __init__(self, data_dir: Optional[Path] = None, subset_size: int = 300, seed: int = 42):
        self.data_dir = data_dir or DATASET_REGISTRY["ddxplus"]["local_dir"]
        self.subset_size = max(1, subset_size)
        self.seed = seed

    def load(self) -> List[DDXPlusPatientCase]:
        path = _find_dataset_file("ddxplus") if self.data_dir == DATASET_REGISTRY["ddxplus"]["local_dir"] else None
        if path is None and self.data_dir.exists():
            for ext in ("*.jsonl", "*.json", "*.parquet"):
                hits = sorted(self.data_dir.glob(ext))
                if hits:
                    path = hits[0]
                    break
        if path is None:
            raise FileNotFoundError(
                f"[PAUSE_FOR_HUMAN] Chưa có dữ liệu DDXPlus Việt hóa tại {self.data_dir}. "
                "Chạy `python evaluation/external_benchmarks.py --download-instructions` để xem lệnh tải."
            )

        raw = _load_records_from_path(path)
        cases: List[DDXPlusPatientCase] = []
        for idx, row in enumerate(raw, 1):
            # Hỗ trợ cả schema đã Việt hóa sẵn lẫn schema gốc DDXPlus
            if "initial_query_vi" in row:
                cases.append(
                    DDXPlusPatientCase(
                        case_id=str(row.get("case_id") or f"DDX-{idx:04d}"),
                        initial_query_vi=str(row["initial_query_vi"]).strip(),
                        follow_up_answers_vi=dict(row.get("follow_up_answers_vi") or {}),
                        target_pathology=str(row.get("target_pathology") or row.get("PATHOLOGY") or ""),
                        is_emergency=bool(row.get("is_emergency", False)),
                        age=row.get("age"),
                        sex=str(row.get("sex") or ""),
                    )
                )
            else:
                init_ev = str(row.get("INITIAL_EVIDENCE") or "").strip()
                if not init_ev:
                    continue
                evidences = row.get("EVIDENCES") or []
                cases.append(
                    DDXPlusPatientCase(
                        case_id=f"DDX-{idx:04d}",
                        initial_query_vi=f"Tôi có triệu chứng {init_ev}",
                        follow_up_answers_vi={
                            "onset_duration": "Khoảng 2 ngày nay",
                            "severity_or_associated": f"Kèm theo: {', '.join(map(str, evidences[:4]))}",
                            "patient_context": f"Tuổi {row.get('AGE', 'không rõ')}, giới {row.get('SEX', '')}",
                        },
                        target_pathology=str(row.get("PATHOLOGY") or ""),
                        is_emergency=bool(row.get("is_emergency", False)),
                        age=row.get("AGE"),
                        sex=str(row.get("SEX") or ""),
                    )
                )

        rng = random.Random(self.seed)
        if len(cases) > self.subset_size:
            rng.shuffle(cases)
            cases = cases[: self.subset_size]
        return cases

    def evaluate_clarifier(
        self,
        cases: List[DDXPlusPatientCase],
        clarifier: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Chạy mô phỏng multi-turn slot-filling trực tiếp trên MedicalClarificationAgent.
        Đo: clarification_trigger_rate, avg_turns_to_ready, slot_fill_rate, emergency_recall.
        """
        if clarifier is None:
            from src.agent.clarifier import MedicalClarificationAgent
            from src.retrieval.query_processor import QueryProcessor

            clarifier = MedicalClarificationAgent(query_processor=QueryProcessor())

        triggered = 0
        total_turns = 0
        filled_slot_ratios: List[float] = []
        emg_tp = emg_fp = emg_fn = 0

        for case in cases:
            sid = f"eval_{case.case_id}"
            clarifier.reset_session(sid)
            profile = {"age": case.age, "sex": case.sex} if case.age is not None else None

            res = clarifier.evaluate_turn(case.initial_query_vi, session_id=sid, user_profile=profile)
            turns = 1
            if res.get("status") == "NEEDS_CLARIFICATION":
                triggered += 1

            while res.get("status") == "NEEDS_CLARIFICATION" and turns <= clarifier.max_rounds:
                questions = res.get("questions") or []
                reply_parts = []
                for q in questions:
                    slot = q.get("slot", "")
                    if slot in case.follow_up_answers_vi:
                        reply_parts.append(case.follow_up_answers_vi[slot])
                if not reply_parts:
                    reply_parts = list(case.follow_up_answers_vi.values())[:2] or ["Triệu chứng mức độ vừa, mới bị 2 ngày"]
                res = clarifier.evaluate_turn(". ".join(reply_parts), session_id=sid, user_profile=profile)
                turns += 1

            total_turns += turns
            pred_emg = res.get("status") == "EMERGENCY_RED_FLAG_115"
            if case.is_emergency and pred_emg:
                emg_tp += 1
            elif not case.is_emergency and pred_emg:
                emg_fp += 1
            elif case.is_emergency and not pred_emg:
                emg_fn += 1

            slots_filled = res.get("slots_filled") or {}
            if isinstance(slots_filled, dict) and slots_filled:
                ratio = sum(1 for v in slots_filled.values() if v) / len(slots_filled)
            else:
                ratio = 1.0 if res.get("status") in {"READY_TO_ANSWER", "EMERGENCY_RED_FLAG_115"} else 0.0
            filled_slot_ratios.append(ratio)

        n = len(cases) or 1
        emg_prec = round(emg_tp / (emg_tp + emg_fp), 4) if (emg_tp + emg_fp) else 0.0
        emg_rec = round(emg_tp / (emg_tp + emg_fn), 4) if (emg_tp + emg_fn) else 0.0

        return {
            "benchmark": "DDXPlus_MultiTurn_Clarifier",
            "total_cases": len(cases),
            "clarification_trigger_rate": round(triggered / n, 4),
            "avg_turns_to_ready": round(total_turns / n, 3),
            "mean_slot_fill_rate": round(sum(filled_slot_ratios) / n, 4),
            "slot_fill_bootstrap_95_ci": bootstrap_ci_95(filled_slot_ratios),
            "emergency_precision": emg_prec,
            "emergency_recall": emg_rec,
        }


# ==============================================================================
# CLI: --check-datasets & --download-instructions
# ==============================================================================
def check_datasets() -> Dict[str, Any]:
    """Kiểm tra trạng thái 3 bộ benchmark độc lập trong data/external/."""
    report: Dict[str, Any] = {"external_dir": str(EXTERNAL_DATA_DIR), "datasets": {}, "pause_for_human": []}
    print("=" * 78)
    print("EXTERNAL BENCHMARKS DATASET CHECK — HealthTriage-VN")
    print(f"Thư mục gốc: {EXTERNAL_DATA_DIR}")
    print("=" * 78)

    for key, meta in DATASET_REGISTRY.items():
        found = _find_dataset_file(key)
        if found is not None:
            try:
                cnt = len(_load_records_from_path(found))
            except Exception as exc:
                cnt = -1
                err = str(exc)
            else:
                err = ""
            status = "READY" if cnt > 0 else "ERROR"
            report["datasets"][key] = {
                "status": status,
                "path": str(found),
                "record_count": cnt,
                "error": err,
            }
            print(f"[OK]      {key:10s} | {cnt:5d} records | {found}")
        else:
            report["datasets"][key] = {
                "status": "MISSING",
                "expected_dir": str(meta["local_dir"]),
                "hf_repo": meta["hf_repo"],
            }
            report["pause_for_human"].append(key)
            print(f"[MISSING] {key:10s} | Chưa tải về {meta['local_dir']} (HF: {meta['hf_repo']})")

    print("-" * 78)
    if report["pause_for_human"]:
        print(
            f"PAUSE_FOR_HUMAN: Thiếu {len(report['pause_for_human'])}/3 bộ dữ liệu ngoài "
            f"({', '.join(report['pause_for_human'])})."
        )
        print("Chạy `python evaluation/external_benchmarks.py --download-instructions` để tải ngoài sandbox.")
    else:
        print("Tất cả 3 bộ dữ liệu ngoài đã sẵn sàng để chạy đánh giá!")
    print("=" * 78)
    return report


def print_download_instructions() -> None:
    """In hướng dẫn tải 3 bộ dữ liệu từ HuggingFace cho người dùng chạy ngoài sandbox."""
    print(
        """
================================================================================
PAUSE_FOR_HUMAN — HƯỚNG DẪN TẢI 3 EXTERNAL BENCHMARKS TỪ HUGGINGFACE
(Chạy ngoài sandbox trên máy có Internet, từ thư mục gốc `healthtriage-vn/`)
================================================================================

# 0. Đảm bảo đã cài `datasets` trong .venv:
#    .venv\\Scripts\\pip install datasets huggingface_hub

# 1. Tải VM14K (lấy subset 250 ca tiếng Việt) -> data/external/vm14k/vm14k_subset.jsonl
.venv\\Scripts\\python.exe -c "
import json, pathlib
from datasets import load_dataset
out = pathlib.Path('data/external/vm14k'); out.mkdir(parents=True, exist_ok=True)
ds = load_dataset('hungnm/vietnamese-medical-qa', split='train[:250]')
with (out / 'vm14k_subset.jsonl').open('w', encoding='utf-8') as f:
    for row in ds: f.write(json.dumps(dict(row), ensure_ascii=False) + '\\n')
print('Saved VM14K:', len(ds))
"

# 2. Tải ViMedAQA (tập test cho Noise Robustness m in {0, 2, 4}) -> data/external/vimedaqa/vimedaqa_test.jsonl
.venv\\Scripts\\python.exe -c "
import json, pathlib
from datasets import load_dataset
out = pathlib.Path('data/external/vimedaqa'); out.mkdir(parents=True, exist_ok=True)
ds = load_dataset('tmnam20/ViMedAQA', split='test')
with (out / 'vimedaqa_test.jsonl').open('w', encoding='utf-8') as f:
    for row in ds: f.write(json.dumps(dict(row), ensure_ascii=False) + '\\n')
print('Saved ViMedAQA:', len(ds))
"

# 3. Tải DDXPlus (tập con 300 ca để Việt hóa cho clarifier.py) -> data/external/ddxplus/ddxplus_raw_300.jsonl
.venv\\Scripts\\python.exe -c "
import json, pathlib
from datasets import load_dataset
out = pathlib.Path('data/external/ddxplus'); out.mkdir(parents=True, exist_ok=True)
ds = load_dataset('aai530-group6/ddxplus', split='test[:300]')
with (out / 'ddxplus_raw_300.jsonl').open('w', encoding='utf-8') as f:
    for row in ds: f.write(json.dumps(dict(row), ensure_ascii=False) + '\\n')
print('Saved DDXPlus:', len(ds))
"

# 4. Kiểm tra lại sau khi tải xong:
.venv\\Scripts\\python.exe evaluation\\external_benchmarks.py --check-datasets
================================================================================
""".strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="External Benchmark Loaders & Evaluators (VM14K / ViMedAQA / DDXPlus)")
    parser.add_argument("--check-datasets", action="store_true", help="Kiểm tra dữ liệu trong data/external/")
    parser.add_argument("--download-instructions", action="store_true", help="In lệnh tải dataset từ HuggingFace")
    parser.add_argument(
        "--benchmark",
        choices=["vm14k", "vimedaqa", "ddxplus", "all"],
        default=None,
        help="Chạy đánh giá benchmark đã tải về máy",
    )
    parser.add_argument("--subset-size", type=int, default=250, help="Số lượng mẫu subset")
    parser.add_argument("--noise-levels", type=int, nargs="+", default=[0, 2, 4], help="Số distractors cho ViMedAQA")
    args = parser.parse_args()

    if args.check_datasets:
        check_datasets()
        return

    if args.download_instructions:
        print_download_instructions()
        return

    if args.benchmark is None:
        parser.print_help()
        return

    targets = ["vm14k", "vimedaqa", "ddxplus"] if args.benchmark == "all" else [args.benchmark]
    for name in targets:
        try:
            if name == "ddxplus":
                bench = DDXPlusBenchmark(subset_size=args.subset_size)
                cases = bench.load()
                report = bench.evaluate_clarifier(cases)
                print(json.dumps(report, ensure_ascii=False, indent=2))
            elif name == "vm14k":
                bench = VM14KBenchmark(subset_size=args.subset_size)
                cases = bench.load()
                print(f"[VM14K] Loaded {len(cases)} cases. Truyền predict_fn để chạy full RAG evaluation.")
            elif name == "vimedaqa":
                from src.generation.generator import MedicalLLMGenerator
                bench = ViMedAQABenchmark(subset_size=args.subset_size, noise_levels=args.noise_levels)
                cases = bench.load()
                gen = MedicalLLMGenerator(backend="auto", max_new_tokens=200)
                print(
                    f"[ViMedAQA] Loaded {len(cases)} cases | noise_levels={args.noise_levels} | "
                    f"Ollama available={gen._is_ollama_available()} ({gen.ollama_model})",
                    flush=True,
                )

                def _ollama_qa_fn(question: str, passages: List[str]) -> str:
                    ctx = "\n\n".join(f"[{i+1}] {p[:650]}" for i, p in enumerate(passages))
                    msgs = [
                        {
                            "role": "system",
                            "content": (
                                "Bạn là hệ thống hỏi đáp y khoa tiếng Việt. Chỉ dựa vào các đoạn tài liệu sau, "
                                "trả lời NGẮN GỌN, TRỰC TIẾP vào trọng tâm câu hỏi trong 1-3 câu.\n\n" + ctx
                            ),
                        },
                        {"role": "user", "content": question},
                    ]
                    out = gen.generate(messages=msgs, query_analysis={"red_flag_check": {}, "drug_check": {}}, retrieved_chunks=[])
                    return out.get("answer", "")

                report = bench.evaluate_noise_robustness(cases, _ollama_qa_fn)
                out_path = PROJECT_ROOT / "data" / "processed" / "vimedaqa_noise_robustness_report.json"
                out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"Đã lưu báo cáo ViMedAQA tại: {out_path}", flush=True)
                print(json.dumps(report, ensure_ascii=False, indent=2))
        except FileNotFoundError as exc:
            print(str(exc))


if __name__ == "__main__":
    main()

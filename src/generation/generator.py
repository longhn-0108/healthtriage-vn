import os
import json
from typing import List, Dict, Any, Optional
import requests

from src.config import (
    LLM_HF_MODEL_NAME,
    LLM_OLLAMA_MODEL_NAME,
    LLM_OLLAMA_BASE_URL,
    LLM_QLORA_ADAPTER_DIR,
)


class MedicalLLMGenerator:
    """
    Bộ Sinh Câu Trả Lời Y Khoa hỗ trợ kiến trúc LLM của dự án:
      1. Local Demo qua Ollama (`qwen2.5:3b`)
      2. Local HuggingFace (`Qwen/Qwen2.5-3B-Instruct`) + tuỳ chọn nạp `QLoRA Adapter` đã Fine-tune
      3. Chế độ Evidence-Grounded Structured Fallback (khi chạy test nhanh không bật LLM server)
    """

    def __init__(
        self,
        backend: str = "auto",  # "auto" | "ollama" | "hf_local" | "extractive_fallback"
        ollama_model: str = LLM_OLLAMA_MODEL_NAME,
        hf_model_name: str = LLM_HF_MODEL_NAME,
        qlora_adapter_dir: Optional[str] = None,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
    ):
        self.backend = backend
        self.ollama_model = ollama_model
        self.hf_model_name = hf_model_name
        self.qlora_adapter_dir = qlora_adapter_dir or (
            str(LLM_QLORA_ADAPTER_DIR) if LLM_QLORA_ADAPTER_DIR.exists() else None
        )
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        self._hf_model = None
        self._hf_tokenizer = None

    def _is_ollama_available(self) -> bool:
        try:
            resp = requests.get(f"{LLM_OLLAMA_BASE_URL}/api/tags", timeout=1.5)
            return resp.status_code == 200
        except Exception:
            return False

    _CJK_PHRASE_MAP = {
        "谨遵医嘱": "tuân thủ chỉ định của bác sĩ",
        "遵医嘱": "tuân thủ chỉ định của bác sĩ",
        "延误病情": "làm chậm trễ việc điều trị",
        "及时就医": "đi khám bác sĩ kịp thời",
        "立即就医": "đi khám bác sĩ ngay",
        "加重": "nặng hơn",
        "解答直接": "Giải đáp trực tiếp",
        "注意安全": "Lưu ý an toàn",
        "需要何时看医生": "Khi nào cần đi khám bác sĩ",
    }

    @classmethod
    def _sanitize_cjk_leakage(cls, text: str) -> str:
        """Lọc triệt để ký tự chữ Hán/tiếng Trung nếu Qwen2.5-3B vô tình pha trộn."""
        import re
        if not text:
            return text
        out = text
        for zh, vi in cls._CJK_PHRASE_MAP.items():
            if zh in out:
                out = out.replace(zh, f" {vi} ")
        # Xoá mọi ký tự CJK còn sót (nếu có) và gom khoảng trắng thừa
        out = re.sub(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", "", out)
        out = re.sub(r"[，。；：！？]", lambda m: {",": ",", "，": ", ", "。": ".", "；": ";", "：": ":", "！": "!", "？": "?"}[m.group(0)], out)
        out = re.sub(r" {2,}", " ", out)
        return out

    @staticmethod
    def _clean_repetition_loop(text: str) -> str:
        """Cắt bỏ các dòng lặp vô hạn (nếu model 3B rơi vào vòng lặp câu)."""
        lines = text.splitlines()
        cleaned = []
        seen_norm = {}
        for ln in lines:
            norm = " ".join(ln.strip().lower().split())
            if len(norm) >= 18:
                seen_norm[norm] = seen_norm.get(norm, 0) + 1
                if seen_norm[norm] >= 2:
                    continue
            cleaned.append(ln)
        return "\n".join(cleaned).strip()

    def _generate_ollama(self, messages: List[Dict[str, str]]) -> str:
        payload = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": max(self.temperature, 0.15),
                "top_p": 0.9,
                "repeat_penalty": 1.05,
                "repeat_last_n": 64,
                "num_predict": self.max_new_tokens,
                "num_ctx": 4096,
            },
        }
        resp = requests.post(f"{LLM_OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        raw = data.get("message", {}).get("content", "").strip()
        return self._sanitize_cjk_leakage(self._clean_repetition_loop(raw))

    def stream_ollama(self, messages: List[Dict[str, str]]):
        """Stream từng token từ Ollama kèm bộ chống lặp câu và lọc chữ Hán."""
        payload = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": max(self.temperature, 0.15),
                "top_p": 0.9,
                "repeat_penalty": 1.05,
                "repeat_last_n": 64,
                "num_predict": self.max_new_tokens,
                "num_ctx": 4096,
            },
        }
        line_buf = ""
        seen_lines = {}
        with requests.post(f"{LLM_OLLAMA_BASE_URL}/api/chat", json=payload, stream=True, timeout=120) as resp:
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line.decode("utf-8"))
                tok = chunk.get("message", {}).get("content", "")
                if tok:
                    tok = self._sanitize_cjk_leakage(tok)
                    if not tok:
                        continue
                    line_buf += tok
                    should_stop = False
                    while "\n" in line_buf:
                        finished, line_buf = line_buf.split("\n", 1)
                        norm = " ".join(finished.strip().lower().split())
                        if len(norm) >= 18:
                            seen_lines[norm] = seen_lines.get(norm, 0) + 1
                            if seen_lines[norm] >= 2:
                                should_stop = True
                                break
                    if should_stop:
                        break
                    yield tok
                if chunk.get("done", False):
                    break

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._hf_tokenizer = AutoTokenizer.from_pretrained(self.hf_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.hf_model_name,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        if self.qlora_adapter_dir and os.path.exists(self.qlora_adapter_dir):
            from peft import PeftModel
            base_model = PeftModel.from_pretrained(base_model, self.qlora_adapter_dir)
        self._hf_model = base_model.eval()

    def _generate_hf_local(self, messages: List[Dict[str, str]]) -> str:
        import torch

        self._ensure_hf_loaded()
        prompt_text = self._hf_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_tokenizer([prompt_text], return_tensors="pt").to(self._hf_model.device)
        with torch.no_grad():
            generated_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=max(self.temperature, 1e-3),
                do_sample=self.temperature > 0,
            )
        out_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self._hf_tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0].strip()

    @staticmethod
    def _generate_extractive_fallback(
        query_analysis: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """Tổng hợp có cấu trúc trực tiếp từ bằng chứng RAG & Guardrail khi chưa bật Ollama/HF."""
        parts = []
        drug_check = query_analysis.get("drug_check", {})
        for d in drug_check.get("mentioned_drugs", []):
            if d["prescription_status"] == "ETC":
                parts.append(
                    f"⚠️ **[Chốt chặn Thuốc Kê Đơn - ETC]:** **{d['drug_name_vi']} ({d['international_name_inn']})** "
                    "là thuốc kê đơn bắt buộc. Người bệnh tuyệt đối không tự ý mua sử dụng khi chưa có chỉ định của bác sĩ."
                )
            else:
                parts.append(
                    f"💊 **[Thông tin Thuốc Không Kê Đơn - OTC]:** **{d['drug_name_vi']} ({d['international_name_inn']})** "
                    f"(Phạm vi OTC: `{d['otc_route_scope']}` | Dạng hợp lệ: {', '.join(d['otc_allowed_dosage_forms'])})."
                )

        if retrieved_chunks:
            parts.append("### 📋 Thông tin Y khoa từ Phác đồ Bộ Y tế & Giáo trình:")
            for idx, ch in enumerate(retrieved_chunks[:3], 1):
                parts.append(
                    f"**{idx}. [{ch.get('context_header')}] (Mã: `{ch.get('chunk_id')}`, Trang {ch.get('page_range')}):**\n"
                    f"{ch.get('content', '').strip()}"
                )

        triage = query_analysis.get("triage_scenario", {})
        if triage.get("referral_specialties"):
            parts.append(
                f"\n🏥 **Định hướng Chuyên khoa:** {', '.join(triage['referral_specialties'])}\n"
                "ℹ️ *Lưu ý: Thông tin trên chỉ mang tính hỗ trợ định hướng ban đầu, không thay thế chẩn đoán hay đơn thuốc của bác sĩ.*"
            )
        return "\n\n".join(parts)

    def generate(
        self,
        messages: List[Dict[str, str]],
        query_analysis: Optional[Dict[str, Any]] = None,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        active_backend = self.backend
        if active_backend == "auto":
            active_backend = "ollama" if self._is_ollama_available() else "extractive_fallback"

        if active_backend == "ollama":
            try:
                ans = self._generate_ollama(messages)
                return {"answer": ans, "backend_used": f"ollama/{self.ollama_model}"}
            except Exception as e:
                if query_analysis is not None and retrieved_chunks is not None:
                    ans = self._generate_extractive_fallback(query_analysis, retrieved_chunks)
                    return {"answer": ans, "backend_used": f"extractive_fallback (ollama_error: {e})"}
                raise

        if active_backend == "hf_local":
            ans = self._generate_hf_local(messages)
            return {"answer": ans, "backend_used": f"hf_local/{self.hf_model_name}"}

        ans = self._generate_extractive_fallback(query_analysis or {}, retrieved_chunks or [])
        return {"answer": ans, "backend_used": "extractive_fallback"}

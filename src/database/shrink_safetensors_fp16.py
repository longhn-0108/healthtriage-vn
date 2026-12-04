r"""
Chuyển đổi file model.safetensors nặng (float32 ~2.16 GB) sang định dạng
float16 chia 4 shard nhỏ (~270 MB/shard) chuẩn HuggingFace mà KHÔNG dùng torch hay mmap.

Giải quyết triệt để lỗi Windows:
  OSError: The paging file is too small for this operation to complete. (os error 1455)
và tiết kiệm ~1.08 GB dung lượng ổ cứng (RAM đỉnh điểm chỉ ~280 MB).

Cách chạy:
  .\.venv\Scripts\python.exe src\database\shrink_safetensors_fp16.py
"""

import gc
import json
import struct
from pathlib import Path
import numpy as np


def write_safetensors_shard(shard_path: Path, tensors_dict: dict) -> int:
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    raw_buffers = []

    for name, (dtype_str, shape, raw_bytes) in tensors_dict.items():
        nbytes = len(raw_bytes)
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        raw_buffers.append(raw_bytes)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(shard_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        for buf in raw_buffers:
            out_f.write(buf)

    return offset


def convert_to_sharded_fp16(model_dir: Path, max_shard_bytes: int = 280 * 1024 * 1024) -> None:
    src_file = model_dir / "model.safetensors"
    if not src_file.exists():
        print(f"[Skip] Không tìm thấy {src_file} (có thể đã được chia shard trước đó).")
        return

    print(f"=== ĐANG CHUYỂN ĐỔI SANG FP16 SHARDED (KHÔNG DÙNG TORCH/MMAP): {src_file} ===")
    with open(src_file, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base_offset = 8 + header_len

        # Pass 1: Lập kế hoạch chia shard chỉ từ metadata (tốn 0 MB RAM)
        tensor_keys = [k for k in header.keys() if k != "__metadata__"]
        key_groups = []
        cur_keys = []
        cur_est_bytes = 0

        for key in tensor_keys:
            info = header[key]
            raw_len = info["data_offsets"][1] - info["data_offsets"][0]
            est_len = raw_len // 2 if info["dtype"] == "F32" else raw_len
            if cur_keys and (cur_est_bytes + est_len > max_shard_bytes):
                key_groups.append(cur_keys)
                cur_keys = []
                cur_est_bytes = 0
            cur_keys.append(key)
            cur_est_bytes += est_len
        if cur_keys:
            key_groups.append(cur_keys)

        # Pass 2: Đọc và ghi từng shard một rồi giải phóng ngay (~280 MB RAM đỉnh điểm)
        num_shards = len(key_groups)
        weight_map = {}
        total_size = 0

        for idx, keys in enumerate(key_groups, 1):
            shard_tensors = {}
            for key in keys:
                info = header[key]
                dtype = info["dtype"]
                shape = info["shape"]
                start, end = info["data_offsets"]
                f.seek(data_base_offset + start)
                raw = f.read(end - start)
                if dtype == "F32":
                    out_bytes = np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
                    out_dtype = "F16"
                else:
                    out_bytes = raw
                    out_dtype = dtype
                del raw
                shard_tensors[key] = (out_dtype, shape, out_bytes)

            shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            written = write_safetensors_shard(model_dir / shard_name, shard_tensors)
            total_size += written
            for k in keys:
                weight_map[k] = shard_name
            del shard_tensors
            gc.collect()
            print(f"  + Đã ghi {shard_name} ({written / (1024 * 1024):.1f} MB)")

    index_path = model_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["dtype"] = "bfloat16"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    src_file.unlink()
    print(f"==> HOÀN TẤT! Tổng dung lượng mới: {total_size / (1024 * 1024):.1f} MB ({num_shards} shards). Đã xóa file 2.16 GB cũ.")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    target_dir = project_root / "models" / "embeddings" / "bge_m3_finetuned"
    convert_to_sharded_fp16(target_dir)

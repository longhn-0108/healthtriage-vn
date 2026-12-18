import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.retrieval.query_processor import QueryProcessor, normalize_unsigned_vietnamese


# ==============================================================================
# 1. CẤU HÌNH NHÃN TIẾNG VIỆT THÂN THIỆN & NGÂN HÀNG CÂU HỎI HỎI LẠI (OPQRST)
# ==============================================================================
SYMPTOM_GROUP_LABELS_VI: Dict[str, str] = {
    "SYM_01_FEVER": "Sốt cấp tính",
    "SYM_02_COUGH_RESPIRATORY": "Ho & Đường hô hấp",
    "SYM_03_ABDOMINAL_PAIN_DYSPEPSIA": "Đau bụng & Tiêu hóa",
    "SYM_04_DIARRHEA_VOMITING": "Tiêu chảy & Nôn ói",
    "SYM_05_HEADACHE_DIZZINESS": "Đau đầu & Chóng mặt",
    "SYM_06_CHEST_PALPITATION_BP": "Tim mạch & Huyết áp",
    "SYM_07_MUSCULOSKELETAL_JOINT_PAIN": "Cơ xương khớp",
    "SYM_08_DERMATOLOGY_ALLERGY": "Da liễu & Dị ứng",
    "SYM_09_URINARY_RENAL": "Tiết niệu & Thận",
    "SYM_10_ENT_ORAL_EYE": "Tai Mũi Họng, Mắt & Răng",
    "SYM_11_OBGYN_WOMEN_HEALTH": "Sản Phụ khoa",
    "SYM_12_PEDIATRIC_CARE": "Chăm sóc Nhi khoa",
    "SYM_13_ENDOCRINE_METABOLIC": "Nội tiết & Chuyển hóa",
    "SYM_14_GENERAL_MEDICATION_INQUIRY": "Thông tin thuốc & Triệu chứng chung",
}

# Câu hỏi làm rõ triệu chứng khi người dùng mô tả quá chung chung ("tôi bị đau", "mệt quá", "uống thuốc gì")
ULTRA_VAGUE_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "q_vague_symptom",
        "slot": "location_or_quality",
        "text": "Bạn đang khó chịu hoặc đau ở vùng nào, triệu chứng chính là gì?",
        "quick_options": [
            "Đau đầu / chóng mặt",
            "Đau bụng / khó tiêu",
            "Sốt / ớn lạnh",
            "Ho / đau họng / sổ mũi",
            "Đau nhức cơ khớp / mỏi người",
        ],
    },
    {
        "id": "q_vague_onset",
        "slot": "onset_duration",
        "text": "Tình trạng này bắt đầu từ bao lâu rồi?",
        "quick_options": [
            "Mới hôm nay (dưới 24 giờ)",
            "2 – 3 ngày nay",
            "4 – 7 ngày nay",
            "Kéo dài trên 1 tuần",
        ],
    },
    {
        "id": "q_vague_severity",
        "slot": "severity_or_associated",
        "text": "Mức độ hiện tại ra sao và có kèm sốt, buồn nôn hay triệu chứng nào khác không?",
        "quick_options": [
            "Mức độ nhẹ, sinh hoạt bình thường",
            "Mức độ vừa, gây mệt mỏi",
            "Đau/mệt nhiều, kèm sốt hoặc buồn nôn",
            "Không có triệu chứng kèm theo",
        ],
    },
]

# Câu hỏi cho trường hợp hỏi chung về thuốc ("uống thuốc gì", "nên dùng thuốc nào") chưa nêu triệu chứng
MEDICATION_VAGUE_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "q_med_symptom",
        "slot": "location_or_quality",
        "text": "Bạn đang muốn tìm thuốc hỗ trợ cho triệu chứng hoặc vấn đề sức khỏe nào?",
        "quick_options": [
            "Hạ sốt / giảm đau đầu",
            "Ho / đau họng / cảm cúm",
            "Đau dạ dày / đầy bụng / tiêu chảy",
            "Dị ứng / ngứa / nổi mề đay",
        ],
    },
    {
        "id": "q_med_onset",
        "slot": "onset_duration",
        "text": "Triệu chứng đã xuất hiện bao lâu và mức độ ra sao?",
        "quick_options": [
            "Mới bị 1 – 2 ngày, mức độ nhẹ",
            "Đã 3 – 5 ngày, chưa đỡ",
            "Kéo dài trên 1 tuần",
        ],
    },
    {
        "id": "q_med_context",
        "slot": "patient_context",
        "text": "Người dùng thuốc là ai, có đang mang thai, bệnh nền hay dị ứng thuốc nào không?",
        "quick_options": [
            "Người lớn khỏe mạnh, không bệnh nền",
            "Trẻ em (cần cân nhắc tuổi/cân nặng)",
            "Phụ nữ mang thai / cho con bú",
            "Có bệnh nền (gan, thận, dạ dày, huyết áp...)",
        ],
    },
]

# Ngân hàng câu hỏi làm rõ theo từng nhóm triệu chứng Tầng 4 (ngắn gọn, dễ bấm quick_options)
SYMPTOM_CLARIFY_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "SYM_01_FEVER": [
        {
            "id": "q_fever_temp",
            "slot": "severity_or_associated",
            "text": "Nhiệt độ cao nhất đo được khoảng bao nhiêu độ C và có triệu chứng kèm theo không?",
            "quick_options": [
                "Sốt nhẹ 37.5 – 38.4°C",
                "Sốt vừa 38.5 – 39°C",
                "Sốt cao trên 39°C",
                "Kèm đau họng / ho / sổ mũi",
                "Kèm đau nhức người / phát ban",
            ],
        },
        {
            "id": "q_fever_onset",
            "slot": "onset_duration",
            "text": "Tình trạng sốt bắt đầu từ mấy ngày nay?",
            "quick_options": [
                "Mới sốt hôm nay (dưới 24 giờ)",
                "Sốt 2 ngày nay",
                "Sốt từ 3 ngày trở lên",
                "Sốt kéo dài trên 5 ngày",
            ],
        },
        {
            "id": "q_fever_quality",
            "slot": "location_or_quality",
            "text": "Kiểu sốt như thế nào và uống thuốc hạ sốt có đáp ứng không?",
            "quick_options": [
                "Sốt từng cơn kèm ớn lạnh / rét run",
                "Sốt nóng âm ỉ cả ngày",
                "Uống thuốc hạ sốt có giảm nhiệt",
                "Uống thuốc hạ sốt nhưng nhanh sốt lại",
            ],
        },
        {
            "id": "q_fever_context",
            "slot": "patient_context",
            "text": "Người bị sốt bao nhiêu tuổi, có đang mang thai hoặc có bệnh nền nào không?",
            "quick_options": [
                "Người lớn khỏe mạnh",
                "Trẻ em / trẻ nhỏ",
                "Phụ nữ mang thai / cho con bú",
                "Người cao tuổi hoặc có bệnh nền",
            ],
        },
    ],
    "SYM_02_COUGH_RESPIRATORY": [
        {
            "id": "q_resp_quality",
            "slot": "location_or_quality",
            "text": "Bạn bị ho khan hay ho có đờm, và có kèm đau rát họng hay sổ mũi không?",
            "quick_options": [
                "Ho khan, ngứa cổ họng",
                "Ho có đờm trắng trong",
                "Ho có đờm vàng hoặc xanh đặc",
                "Kèm đau rát họng / sổ mũi / nghẹt mũi",
            ],
        },
        {
            "id": "q_resp_onset",
            "slot": "onset_duration",
            "text": "Triệu chứng ho / đau họng kéo dài bao lâu rồi?",
            "quick_options": [
                "Mới 1 – 3 ngày nay",
                "Khoảng 4 – 7 ngày",
                "Từ 1 – 2 tuần",
                "Kéo dài trên 2 tuần",
            ],
        },
        {
            "id": "q_resp_severity",
            "slot": "severity_or_associated",
            "text": "Bạn có kèm theo sốt, thở khò khè hay đau tức ngực khi ho không?",
            "quick_options": [
                "Không sốt, không khò khè",
                "Kèm sốt nhẹ dưới 38.5°C",
                "Kèm sốt cao hoặc mệt nhiều",
                "Có khò khè / nặng ngực nhẹ",
            ],
        },
        {
            "id": "q_resp_context",
            "slot": "patient_context",
            "text": "Bạn có tiền sử hen phế quản, COPD, trào ngược dạ dày hoặc dị ứng không?",
            "quick_options": [
                "Không có bệnh nền hô hấp",
                "Có tiền sử hen phế quản / dị ứng",
                "Có trào ngược dạ dày",
                "Người cao tuổi / trẻ em",
            ],
        },
    ],
    "SYM_03_ABDOMINAL_PAIN_DYSPEPSIA": [
        {
            "id": "q_abd_location",
            "slot": "location_or_quality",
            "text": "Bạn đau ở vị trí nào của bụng và kiểu đau ra sao?",
            "quick_options": [
                "Đau vùng thượng vị (trên rốn), nóng rát",
                "Đau quặn quanh rốn",
                "Đau vùng bụng dưới / hố chậu phải",
                "Đau âm ỉ, đầy hơi, ợ chua",
            ],
        },
        {
            "id": "q_abd_onset",
            "slot": "onset_duration",
            "text": "Cơn đau bắt đầu từ khi nào và có liên quan đến bữa ăn không?",
            "quick_options": [
                "Mới đau vài giờ nay",
                "Đau 1 – 3 ngày nay",
                "Đau tái đi tái lại nhiều tuần",
                "Đau tăng khi đói hoặc ngay sau ăn",
            ],
        },
        {
            "id": "q_abd_severity",
            "slot": "severity_or_associated",
            "text": "Mức độ đau thế nào và có kèm sốt, buồn nôn hay tiêu chảy không?",
            "quick_options": [
                "Đau nhẹ đến vừa, không sốt",
                "Kèm buồn nôn / ợ chua / đầy bụng",
                "Kèm tiêu chảy hoặc táo bón",
                "Đau nhiều, kèm sốt",
            ],
        },
        {
            "id": "q_abd_context",
            "slot": "patient_context",
            "text": "Người bệnh có tiền sử viêm loét dạ dày, đang dùng thuốc giảm đau hoặc mang thai không?",
            "quick_options": [
                "Người lớn khỏe mạnh, không bệnh nền",
                "Có tiền sử đau dạ dày / trào ngược",
                "Đang mang thai",
                "Trẻ em / người cao tuổi",
            ],
        },
    ],
    "SYM_04_DIARRHEA_VOMITING": [
        {
            "id": "q_gi_severity",
            "slot": "severity_or_associated",
            "text": "Bạn đi ngoài / nôn khoảng bao nhiêu lần trong 24 giờ và có dấu hiệu khát nước nhiều hay sốt không?",
            "quick_options": [
                "3 – 5 lần/ngày, vẫn uống nước tốt",
                "Trên 5 lần/ngày, mệt và khát nhiều",
                "Kèm sốt hoặc đau quặn bụng",
                "Không sốt, chỉ buồn nôn nhẹ",
            ],
        },
        {
            "id": "q_gi_quality",
            "slot": "location_or_quality",
            "text": "Tính chất phân như thế nào?",
            "quick_options": [
                "Phân lỏng / phân nước, không nhầy máu",
                "Phân lỏng kèm nhầy",
                "Chủ yếu nôn ói, đi ngoài ít",
                "Sau ăn thực phẩm lạ / nghi ngộ độc",
            ],
        },
        {
            "id": "q_gi_onset",
            "slot": "onset_duration",
            "text": "Tình trạng tiêu chảy / nôn ói đã kéo dài bao lâu?",
            "quick_options": [
                "Mới trong hôm nay (dưới 24 giờ)",
                "Đã 2 – 3 ngày",
                "Kéo dài trên 3 ngày",
            ],
        },
        {
            "id": "q_gi_context",
            "slot": "patient_context",
            "text": "Người bệnh là người lớn hay trẻ nhỏ, có bệnh nền nào không?",
            "quick_options": [
                "Người lớn khỏe mạnh",
                "Trẻ em / trẻ nhỏ",
                "Người cao tuổi hoặc có bệnh nền",
                "Phụ nữ mang thai",
            ],
        },
    ],
    "SYM_05_HEADACHE_DIZZINESS": [
        {
            "id": "q_head_location",
            "slot": "location_or_quality",
            "text": "Bạn đau ở vùng nào của đầu hoặc cảm giác chóng mặt kiểu gì?",
            "quick_options": [
                "Đau nửa đầu / vùng thái dương",
                "Đau ê ẩm hai bên trán / vùng xoang",
                "Đau nặng sau gáy / cổ vai gáy",
                "Chóng mặt xoay tròn khi thay đổi tư thế",
            ],
        },
        {
            "id": "q_head_onset",
            "slot": "onset_duration",
            "text": "Triệu chứng bắt đầu từ bao giờ và kéo dài bao lâu?",
            "quick_options": [
                "Mới xuất hiện hôm nay",
                "2 – 3 ngày nay",
                "Tái phát nhiều lần / kéo dài trên 1 tuần",
            ],
        },
        {
            "id": "q_head_severity",
            "slot": "severity_or_associated",
            "text": "Mức độ ra sao và có kèm sốt, buồn nôn, sợ ánh sáng hay tăng huyết áp không?",
            "quick_options": [
                "Nhẹ đến vừa, không sốt",
                "Kèm buồn nôn / nhạy cảm ánh sáng",
                "Kèm ù tai / hoa mắt khi đứng dậy",
                "Đau nhiều, ảnh hưởng sinh hoạt",
            ],
        },
        {
            "id": "q_head_context",
            "slot": "patient_context",
            "text": "Bạn có tiền sử tăng huyết áp, đau nửa đầu (Migraine) hay thiếu ngủ/căng thẳng gần đây không?",
            "quick_options": [
                "Không có bệnh nền, hay căng thẳng/thiếu ngủ",
                "Có tiền sử tăng huyết áp",
                "Có tiền sử đau nửa đầu / tiền đình",
                "Đang mang thai / cho con bú",
            ],
        },
    ],
    "SYM_06_CHEST_PALPITATION_BP": [
        {
            "id": "q_cardio_quality",
            "slot": "location_or_quality",
            "text": "Triệu chứng cụ thể bạn đang gặp là gì (chỉ số huyết áp, nhịp tim, vị trí khó chịu)?",
            "quick_options": [
                "Hồi hộp, tim đập nhanh từng lúc",
                "Huyết áp đo tại nhà tăng cao",
                "Tức ngực nhẹ thoáng qua khi lo âu / sau ăn",
                "Đau nhói nông vùng thành ngực khi ấn",
            ],
        },
        {
            "id": "q_cardio_onset",
            "slot": "onset_duration",
            "text": "Tình trạng này xuất hiện từ khi nào và kéo dài mỗi lần bao lâu?",
            "quick_options": [
                "Mới xuất hiện hôm nay",
                "Lặp lại vài ngày gần đây",
                "Đã theo dõi nhiều tuần / mạn tính",
            ],
        },
        {
            "id": "q_cardio_severity",
            "slot": "severity_or_associated",
            "text": "Bạn có kèm chóng mặt, đau đầu hay đang dùng thuốc huyết áp/tim mạch không?",
            "quick_options": [
                "Không kèm khó thở hay đau thắt ngực",
                "Kèm hoa mắt / đau đầu nhẹ",
                "Đang uống thuốc huyết áp nhưng huyết áp vẫn cao",
                "Chưa từng điều trị bệnh tim mạch",
            ],
        },
    ],
    "SYM_07_MUSCULOSKELETAL_JOINT_PAIN": [
        {
            "id": "q_msk_location",
            "slot": "location_or_quality",
            "text": "Bạn đau ở khớp hoặc vùng cơ nào và có sưng nóng đỏ không?",
            "quick_options": [
                "Đau cổ vai gáy / đau thắt lưng",
                "Đau khớp gối / khớp cổ chân",
                "Đau nhức cơ bắp sau vận động",
                "Khớp có sưng, nóng hoặc cứng buổi sáng",
            ],
        },
        {
            "id": "q_msk_onset",
            "slot": "onset_duration",
            "text": "Cơn đau bắt đầu từ khi nào và có liên quan chấn thương/bê vác nặng không?",
            "quick_options": [
                "Mới đau 1 – 3 ngày nay",
                "Sau chấn thương / té ngã / mang vác nặng",
                "Đau âm ỉ kéo dài trên 1 tuần",
            ],
        },
        {
            "id": "q_msk_severity",
            "slot": "severity_or_associated",
            "text": "Mức độ đau và có kèm tê lan xuống tay/chân hay sốt không?",
            "quick_options": [
                "Đau nhẹ đến vừa, vẫn vận động được",
                "Đau nhiều, hạn chế đi lại / cử động",
                "Có tê bì lan xuống chân hoặc tay",
                "Không sốt, không tê yếu chi",
            ],
        },
    ],
    "SYM_08_DERMATOLOGY_ALLERGY": [
        {
            "id": "q_derm_quality",
            "slot": "location_or_quality",
            "text": "Tổn thương trên da trông như thế nào và xuất hiện ở vùng nào?",
            "quick_options": [
                "Nổi mẩn đỏ / sẩn ngứa như mề đay",
                "Mụn nước nhỏ hoặc rát khu trú một vùng",
                "Da khô, bong vảy, ngứa",
                "Phát ban rải rác nhiều vùng trên cơ thể",
            ],
        },
        {
            "id": "q_derm_onset",
            "slot": "onset_duration",
            "text": "Tình trạng da xuất hiện từ bao giờ và có tiếp xúc đồ ăn/thuốc/mỹ phẩm lạ không?",
            "quick_options": [
                "Mới nổi hôm nay",
                "Sau khi ăn hải sản / uống thuốc / dùng mỹ phẩm mới",
                "Đã 2 – 5 ngày nay",
                "Tái phát nhiều lần / kéo dài trên 1 tuần",
            ],
        },
        {
            "id": "q_derm_severity",
            "slot": "severity_or_associated",
            "text": "Mức độ ngứa rát ra sao và có kèm sốt hoặc chảy dịch mủ không?",
            "quick_options": [
                "Ngứa nhẹ đến vừa, không sốt",
                "Ngứa nhiều, khó ngủ",
                "Có sưng đau, rỉ dịch hoặc mủ",
                "Kèm sốt nhẹ",
            ],
        },
    ],
    "SYM_09_URINARY_RENAL": [
        {
            "id": "q_uri_quality",
            "slot": "location_or_quality",
            "text": "Bạn đang gặp triệu chứng tiểu tiện nào nổi bật nhất?",
            "quick_options": [
                "Tiểu buốt, tiểu rắt nhiều lần",
                "Nước tiểu đục hoặc có mùi hôi",
                "Đau tức vùng bụng dưới / hông lưng",
                "Nước tiểu hồng / nghi lẫn máu",
            ],
        },
        {
            "id": "q_uri_onset",
            "slot": "onset_duration",
            "text": "Triệu chứng này bắt đầu từ mấy ngày nay?",
            "quick_options": [
                "Mới 1 – 2 ngày nay",
                "Đã 3 – 5 ngày",
                "Tái phát nhiều lần",
            ],
        },
        {
            "id": "q_uri_severity",
            "slot": "severity_or_associated",
            "text": "Bạn có kèm sốt, ớn lạnh hay đau vùng thắt lưng không?",
            "quick_options": [
                "Không sốt, không đau lưng",
                "Có sốt hoặc ớn lạnh",
                "Đau nhiều vùng hông lưng một bên",
            ],
        },
    ],
    "SYM_10_ENT_ORAL_EYE": [
        {
            "id": "q_ent_location",
            "slot": "location_or_quality",
            "text": "Triệu chứng cụ thể ở mắt, tai, mũi hay răng miệng như thế nào?",
            "quick_options": [
                "Đỏ mắt / cộm ngứa / ra ghèn mắt",
                "Đau tai / ù tai / chảy dịch tai",
                "Nghẹt mũi / đau nhức vùng xoang mặt",
                "Đau răng / sưng nướu / nhiệt miệng",
            ],
        },
        {
            "id": "q_ent_onset",
            "slot": "onset_duration",
            "text": "Tình trạng này bắt đầu từ bao lâu rồi?",
            "quick_options": [
                "Mới 1 – 2 ngày nay",
                "3 – 5 ngày nay",
                "Kéo dài trên 1 tuần",
            ],
        },
        {
            "id": "q_ent_severity",
            "slot": "severity_or_associated",
            "text": "Có kèm giảm thị lực, giảm thính lực, sưng má hay sốt không?",
            "quick_options": [
                "Không sốt, không mờ mắt hay giảm nghe",
                "Đau nhiều hoặc sưng nề",
                "Kèm sốt nhẹ",
            ],
        },
    ],
    "SYM_11_OBGYN_WOMEN_HEALTH": [
        {
            "id": "q_obgyn_quality",
            "slot": "location_or_quality",
            "text": "Triệu chứng chính bạn đang gặp là gì?",
            "quick_options": [
                "Đau bụng kinh trong kỳ kinh",
                "Chậm kinh / rối loạn kinh nguyệt",
                "Khí hư bất thường / ngứa vùng kín",
                "Triệu chứng khó chịu trong thai kỳ",
            ],
        },
        {
            "id": "q_obgyn_onset",
            "slot": "onset_duration",
            "text": "Tình trạng này xuất hiện từ bao lâu rồi?",
            "quick_options": [
                "Mới 1 – 2 ngày nay",
                "Khoảng 3 – 7 ngày",
                "Lặp lại nhiều chu kỳ",
            ],
        },
        {
            "id": "q_obgyn_context",
            "slot": "patient_context",
            "text": "Bạn có khả năng đang mang thai hoặc có sốt/đau bụng dưới dữ dội không?",
            "quick_options": [
                "Không mang thai, mức độ nhẹ đến vừa",
                "Đang mang thai (xin nêu số tuần thai)",
                "Có kèm sốt hoặc đau bụng dưới nhiều",
            ],
        },
    ],
    "SYM_12_PEDIATRIC_CARE": [
        {
            "id": "q_ped_context",
            "slot": "patient_context",
            "text": "Bé bao nhiêu tuổi (hoặc mấy tháng) và cân nặng khoảng bao nhiêu kg?",
            "quick_options": [
                "Dưới 1 tuổi (trẻ nhũ nhi)",
                "Từ 1 – 5 tuổi",
                "Từ 6 – 12 tuổi",
                "Trên 12 tuổi",
            ],
        },
        {
            "id": "q_ped_onset",
            "slot": "onset_duration",
            "text": "Triệu chứng của bé bắt đầu từ mấy ngày nay?",
            "quick_options": [
                "Mới hôm nay (dưới 24 giờ)",
                "2 – 3 ngày nay",
                "Trên 3 ngày chưa đỡ",
            ],
        },
        {
            "id": "q_ped_severity",
            "slot": "severity_or_associated",
            "text": "Bé hiện tại có tỉnh táo, ăn uống/bú tốt không và nhiệt độ cao nhất là bao nhiêu?",
            "quick_options": [
                "Bé tỉnh táo, chơi và bú/uống nước tốt",
                "Bé mệt, ăn uống kém hơn bình thường",
                "Sốt dưới 38.5°C",
                "Sốt từ 38.5°C trở lên",
            ],
        },
    ],
    "SYM_13_ENDOCRINE_METABOLIC": [
        {
            "id": "q_endo_quality",
            "slot": "location_or_quality",
            "text": "Triệu chứng hoặc chỉ số sức khỏe bạn đang quan tâm là gì?",
            "quick_options": [
                "Đường huyết cao / theo dõi đái tháo đường",
                "Mệt mỏi, khát nhiều, tiểu nhiều hoặc sụt cân",
                "Run tay, hồi hộp, nghi vấn tuyến giáp",
                "Hỏi về chế độ ăn uống / thuốc điều trị",
            ],
        },
        {
            "id": "q_endo_onset",
            "slot": "onset_duration",
            "text": "Tình trạng này xuất hiện từ bao lâu rồi?",
            "quick_options": [
                "Mới vài ngày gần đây",
                "Vài tuần nay",
                "Bệnh mạn tính đang theo dõi lâu dài",
            ],
        },
        {
            "id": "q_endo_context",
            "slot": "patient_context",
            "text": "Bạn đã từng được chẩn đoán bệnh nội tiết hay đang dùng thuốc điều trị nào không?",
            "quick_options": [
                "Chưa từng chẩn đoán bệnh nền",
                "Đang điều trị đái tháo đường",
                "Đang điều trị bệnh tuyến giáp",
            ],
        },
    ],
    "SYM_14_GENERAL_MEDICATION_INQUIRY": MEDICATION_VAGUE_QUESTIONS,
}

# Câu hỏi dành riêng cho trẻ em khi phát hiện câu hỏi về trẻ nhưng không rơi vào SYM_12
CHILD_PATIENT_CONTEXT_QUESTION: Dict[str, Any] = {
    "id": "q_child_age_weight",
    "slot": "patient_context",
    "text": "Bé bao nhiêu tuổi (hoặc mấy tháng) và cân nặng khoảng bao nhiêu kg?",
    "quick_options": [
        "Dưới 1 tuổi (trẻ nhũ nhi)",
        "Từ 1 – 5 tuổi",
        "Từ 6 – 12 tuổi",
        "Trên 12 tuổi",
    ],
}

# Cụm từ đệm khi người dùng nhấn "Bỏ qua, trả lời luôn"
FORCE_ANSWER_FILLER_PHRASES = {
    "bỏ qua",
    "bỏ qua, trả lời luôn",
    "trả lời luôn",
    "trả lời ngay",
    "trả lời ngay với thông tin hiện có",
    "trả lời với thông tin hiện có",
}


# ==============================================================================
# 2. REGEX PHÁT HIỆN Ý ĐỊNH, SLOTS & OUT-OF-SCOPE
# ==============================================================================
OUT_OF_SCOPE_TIME_REGEX = re.compile(
    r"(hiện nay|hiện tại|mới nhất|gần đây|năm nay|tháng này|tuần này|bây giờ|"
    r"đang bùng phát|mới có|bán chạy|thông dụng nhất|phổ biến nhất|xu hướng|hot nhất)",
    re.I,
)
OUT_OF_SCOPE_RANK_REGEX = re.compile(
    r"(dịch bệnh|dịch mới|bùng phát|bệnh mới|biến thể mới|nó là bệnh gì|là dịch gì|"
    r"bán chạy|thông dụng nhất|phổ biến nhất|thuốc thông dụng|thuốc phổ biến|"
    r"thuốc nào tốt nhất|thuốc hot)",
    re.I,
)

CHILD_SUBJECT_REGEX = re.compile(
    r"\b(bé|trẻ\s*em|trẻ\s*nhỏ|trẻ\s*sơ\s*sinh|trẻ\s*con|trẻ(?=\s+(?:bị|sốt|ho|nôn|ói|đau|tiêu\s*chảy|uống|dùng|nhà))|"
    r"con\s*nhỏ|con\s*em|con\s*tôi|cháu\s*nhỏ|nhũ\s*nhi|nhi\s*khoa|\d+\s*tháng\s*tuổi)\b",
    re.I,
)

DRUG_PROPERTY_INTENT_REGEX = re.compile(
    r"\b(chống\s*chỉ\s*định|egfr|mức\s*lọc\s*cầu\s*thận|liều|liều\s*dùng|liều\s*tối\s*đa|"
    r"tác\s*dụng\s*phụ|tác\s*dụng\s*không\s*mong\s*muốn|tương\s*tác|cách\s*dùng|cách\s*uống|"
    r"cơ\s*chế|dược\s*động|phác\s*đồ|là\s*thuốc\s*gì|là\s*gì|bao\s*nhiêu|mấy\s*viên|"
    r"có\s*dùng\s*được\s*cho|có\s*uống\s*được|có\s*an\s*toàn|quá\s*liều|bảo\s*quản|"
    r"hoạt\s*chất|nhóm\s*thuốc|chỉ\s*định|thận\s*trọng|kê\s*đơn|không\s*kê\s*đơn|otc|etc|"
    r"uống\s*lúc\s*nào|trước\s*hay\s*sau\s*ăn)\b",
    re.I,
)

GUIDELINE_INTENT_REGEX = re.compile(
    r"\b(theo\s*hướng\s*dẫn|hướng\s*dẫn\s*bộ\s*y\s*tế|phác\s*đồ|tiêu\s*chuẩn\s*chẩn\s*đoán|"
    r"phân\s*độ|phân\s*loại|ngưỡng\s*chẩn\s*đoán|mục\s*tiêu\s*điều\s*trị|chẩn\s*đoán\s*xác\s*định|"
    r"dự\s*phòng|định\s*nghĩa|khuyến\s*cáo\s*của\s*bộ\s*y\s*tế)\b",
    re.I,
)

CONCRETE_SYMPTOM_REGEX = re.compile(
    r"\b(sốt|ớn\s*lạnh|rét\s*run|cảm\s*cúm|cảm\s*lạnh|ho|đau\s*họng|rát\s*họng|sổ\s*mũi|nghẹt\s*mũi|khàn\s*tiếng|"
    r"đau\s*bụng|đau\s*dạ\s*dày|thượng\s*vị|trào\s*ngược|ợ\s*chua|ợ\s*nóng|đầy\s*bụng|khó\s*tiêu|"
    r"tiêu\s*chảy|đi\s*ngoài|nôn|buồn\s*nôn|ói|táo\s*bón|ngộ\s*độc|"
    r"đau\s*đầu|nhức\s*đầu|chóng\s*mặt|hoa\s*mắt|tiền\s*đình|mất\s*ngủ|"
    r"đau\s*ngực|tức\s*ngực|hồi\s*hộp|đánh\s*trống\s*ngực|tăng\s*huyết\s*áp|huyết\s*áp|"
    r"đau\s*lưng|đau\s*khớp|đau\s*cổ|vai\s*gáy|đau\s*gối|đau\s*cơ|bong\s*gân|chuột\s*rút|gout|gút|"
    r"phát\s*ban|mẩn\s*đỏ|mày\s*đay|mề\s*đay|ngứa|dị\s*ứng|mụn\s*nước|zona|nấm\s*da|viêm\s*da|"
    r"tiểu\s*buốt|tiểu\s*rắt|tiểu\s*đêm|tiểu\s*đục|đau\s*hông\s*lưng|sỏi\s*thận|"
    r"đau\s*tai|ù\s*tai|viêm\s*xoang|đỏ\s*mắt|đau\s*mắt|đau\s*răng|sưng\s*nướu|nhiệt\s*miệng|"
    r"đau\s*bụng\s*kinh|chậm\s*kinh|rong\s*kinh|khí\s*hư|viêm\s*phụ\s*khoa|"
    r"đái\s*tháo\s*đường|tiểu\s*đường|đường\s*huyết|tuyến\s*giáp|cường\s*giáp|suy\s*giáp|"
    r"sốt\s*xuất\s*huyết|viêm\s*phổi|hen\s*phế\s*quản|copd)\b",
    re.I,
)

MEDICATION_ASK_REGEX = re.compile(
    r"\b(uống\s*thuốc\s*gì|dùng\s*thuốc\s*gì|thuốc\s*gì|thuốc\s*nào|mua\s*thuốc\s*gì|uống\s*gì)\b",
    re.I,
)

SLOT_ONSET_REGEX = re.compile(
    r"(\b\d+\s*(?:giờ|tiếng|ngày|hôm|tuần|tháng|năm)\b|"
    r"\b(?:hôm\s*qua|tối\s*qua|sáng\s*nay|trưa\s*nay|chiều\s*nay|hôm\s*nay|mới\s*bị|vừa\s*mới|"
    r"vài\s*(?:giờ|ngày|hôm|tuần)|nhiều\s*(?:ngày|tuần|chu\s*kỳ)|kéo\s*dài|đột\s*ngột|"
    r"tái\s*phát|mạn\s*tính|mãn\s*tính|dưới\s*24\s*giờ|trên\s*\d+\s*(?:ngày|tuần)|"
    r"sau\s*(?:khi\s*ăn|bữa\s*ăn|chấn\s*thương|té\s*ngã|vận\s*động))\b)",
    re.I,
)

SLOT_LOCATION_QUALITY_REGEX = re.compile(
    r"\b(thượng\s*vị|hạ\s*sườn|hố\s*chậu|quanh\s*rốn|bụng\s*dưới|bụng\s*trên|trên\s*rốn|bên\s*phải|bên\s*trái|"
    r"nửa\s*đầu|thái\s*dương|sau\s*gáy|vùng\s*trán|cổ\s*vai\s*gáy|thắt\s*lưng|khớp\s*gối|cổ\s*chân|cổ\s*tay|"
    r"vùng\s*xoang|hông\s*lưng|thành\s*ngực|toàn\s*thân|vùng\s*kín|"
    r"âm\s*ỉ|quặn|nóng\s*rát|đau\s*nhói|ê\s*ẩm|ho\s*khan|ho\s*có\s*đờm|đờm\s*(?:trắng|vàng|xanh)|"
    r"phân\s*(?:lỏng|nước|nhầy)|sốt\s*(?:từng\s*cơn|liên\s*tục|âm\s*ỉ)|ớn\s*lạnh|rét\s*run|"
    r"mẩn\s*đỏ|mề\s*đay|mày\s*đay|mụn\s*nước|bong\s*vảy|khô\s*rát|chóng\s*mặt\s*xoay\s*tròn|"
    r"đỏ\s*mắt|ghèn\s*mắt|chảy\s*dịch|đau\s*bụng\s*kinh|khí\s*hư|tiểu\s*buốt|tiểu\s*rắt|"
    r"đau\s*khi\s*đói|đau\s*sau\s*ăn|sưng\s*nóng|cứng\s*khớp|đáp\s*ứng\s*thuốc|giảm\s*nhiệt|nhanh\s*sốt\s*lại)\b",
    re.I,
)

SLOT_SEVERITY_ASSOCIATED_REGEX = re.compile(
    r"(\b(?:3[7-9]|4[0-2])(?:[.,]\d)?\s*(?:độ|°c|c)\b|\b\d+\s*(?:–|-)\s*\d+\s*lần|\b\d+\s*lần/ngày\b|"
    r"\b(?:huyết\s*áp\s*\d+|đường\s*huyết\s*\d+)\b|"
    r"\b(?:nhẹ|vừa|nặng|dữ\s*dội|sốt\s*cao|sốt\s*nhẹ|sốt\s*vừa|liên\s*tục|không\s*giảm|chưa\s*đỡ|"
    r"sinh\s*hoạt\s*bình\s*thường|ảnh\s*hưởng\s*sinh\s*hoạt|hạn\s*chế\s*đi\s*lại|"
    r"kèm\s*(?:sốt|nôn|buồn\s*nôn|tiêu\s*chảy|ho|đau\s*đầu|chóng\s*mặt|phát\s*ban|mệt|ợ\s*chua|đầy\s*bụng|sổ\s*mũi|đau\s*họng|khò\s*khè|ù\s*tai|tê\s*bì)|"
    r"không\s*(?:sốt|nôn|ói|tiêu\s*chảy|ho|khó\s*thở|khò\s*khè|phát\s*ban|tê\s*yếu|có\s*triệu\s*chứng\s*kèm|mờ\s*mắt)|"
    r"tỉnh\s*táo|uống\s*nước\s*tốt|khát\s*nhiều|ăn\s*uống\s*kém|ngứa\s*nhiều|rỉ\s*dịch)\b)",
    re.I,
)

SLOT_PATIENT_CONTEXT_REGEX = re.compile(
    r"(\b\d+\s*(?:tuổi|tháng|kg|cân)\b|"
    r"\b(?:người\s*lớn|người\s*già|người\s*cao\s*tuổi|trẻ\s*nhũ\s*nhi|sơ\s*sinh|"
    r"dưới\s*1\s*tuổi|từ\s*\d+\s*(?:–|-)\s*\d+\s*tuổi|trên\s*\d+\s*tuổi|"
    r"mang\s*thai|có\s*bầu|thai\s*kỳ|cho\s*con\s*bú|không\s*mang\s*thai|"
    r"bệnh\s*nền|không\s*(?:có\s*)?bệnh\s*nền|khỏe\s*mạnh|tiền\s*sử|"
    r"tiểu\s*đường|đái\s*tháo\s*đường|tăng\s*huyết\s*áp|suy\s*thận|suy\s*gan|"
    r"viêm\s*loét\s*dạ\s*dày|hen\s*phế\s*quản|copd|dị\s*ứng\s*thuốc|đang\s*uống\s*thuốc|đang\s*điều\s*trị)\b)",
    re.I,
)

SLOT_CHILD_CONTEXT_REGEX = re.compile(
    r"(\b\d+\s*(?:tuổi|tháng|kg|cân)\b|\b(?:sơ\s*sinh|nhũ\s*nhi|dưới\s*1\s*tuổi|từ\s*\d+\s*(?:–|-)\s*\d+\s*tuổi|trên\s*12\s*tuổi)\b)",
    re.I,
)

STANDALONE_QUESTION_CUE_REGEX = re.compile(
    r"\b(cho\s*(?:tôi|mình|em)\s*hỏi|hỏi\s*về|uống\s*thuốc\s*gì|dùng\s*thuốc\s*gì|"
    r"là\s*bệnh\s*gì|chữa\s*thế\s*nào|làm\s*sao|phải\s*làm\s*sao|nên\s*làm\s*gì|có\s*nên)\b",
    re.I,
)


# ==============================================================================
# 3. CONVERSATION SESSION STORE (THREAD-SAFE + TTL CLEANUP)
# ==============================================================================
@dataclass
class ClarificationSession:
    session_id: str
    original_query: str = ""
    turns: List[str] = field(default_factory=list)
    clarification_round: int = 0
    symptom_group_id: str = ""
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    pending_clarification: bool = False
    asked_slots: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "original_query": self.original_query,
            "turns": list(self.turns),
            "clarification_round": self.clarification_round,
            "symptom_group_id": self.symptom_group_id,
            "collected_slots": dict(self.collected_slots),
            "pending_clarification": self.pending_clarification,
            "asked_slots": list(self.asked_slots),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ConversationSessionStore:
    """Kho lưu trữ trạng thái hội thoại làm rõ triệu chứng (thread-safe, có dọn dẹp TTL)."""

    def __init__(self, ttl_seconds: int = 1800):
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._lock = threading.Lock()
        self._sessions: Dict[str, ClarificationSession] = {}

    def _is_expired(self, session: ClarificationSession, now: float) -> bool:
        return (now - session.updated_at) > self.ttl_seconds

    def cleanup_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired_ids = [
                sid for sid, sess in self._sessions.items() if self._is_expired(sess, now)
            ]
            for sid in expired_ids:
                del self._sessions[sid]
            return len(expired_ids)

    def get(self, session_id: str) -> Optional[ClarificationSession]:
        if not session_id:
            return None
        now = time.time()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return None
            if self._is_expired(sess, now):
                del self._sessions[session_id]
                return None
            return sess

    def get_or_create(self, session_id: Optional[str] = None) -> ClarificationSession:
        now = time.time()
        with self._lock:
            # Dọn dẹp nhẹ các phiên đã hết hạn
            expired_ids = [
                sid for sid, sess in self._sessions.items() if self._is_expired(sess, now)
            ]
            for sid in expired_ids:
                del self._sessions[sid]

            sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
            sess = self._sessions.get(sid)
            if sess is None:
                sess = ClarificationSession(session_id=sid, created_at=now, updated_at=now)
                self._sessions[sid] = sess
            else:
                sess.updated_at = now
            return sess

    def clear_pending(self, session_id: str) -> None:
        if not session_id:
            return
        now = time.time()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                sess.original_query = ""
                sess.turns = []
                sess.clarification_round = 0
                sess.symptom_group_id = ""
                sess.collected_slots = {}
                sess.pending_clarification = False
                sess.asked_slots = []
                sess.updated_at = now

    def reset(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False


# ==============================================================================
# 4. MEDICAL CLARIFICATION AGENT (SAFETY-FIRST STATE MACHINE)
# ==============================================================================
class MedicalClarificationAgent:
    """
    Agent Hỏi lại Lâm sàng Chủ động (Interactive Clarification Agent) theo nguyên tắc Safety-First:
      - Luôn quét Cờ đỏ Cấp cứu 115 (Tầng 5) TRƯỚC TIÊN trên cả lượt hiện tại lẫn nội dung gộp.
      - Bỏ qua hỏi lại với câu hỏi tra cứu thuốc/phác đồ cụ thể hoặc đã đủ >= 2 slot lâm sàng.
      - Tự động cá nhân hóa theo hồ sơ sức khỏe (`user_profile`) để không hỏi lặp lại tuổi/thai kỳ/bệnh nền.
      - Giới hạn tối đa `max_rounds = 2` và hỗ trợ `force_answer = True` để không bao giờ lặp vô hạn.
    """

    def __init__(
        self,
        query_processor: QueryProcessor,
        session_store: Optional[ConversationSessionStore] = None,
        max_rounds: int = 2,
    ):
        self.query_processor = query_processor
        self.session_store = session_store or ConversationSessionStore()
        self.max_rounds = max(1, int(max_rounds))

    # ------------------------------------------------------------------
    # Các hàm kiểm tra nội bộ
    # ------------------------------------------------------------------
    @staticmethod
    def _is_out_of_scope_trend(normalized_text: str) -> bool:
        q_low = normalized_text.lower()
        return bool(OUT_OF_SCOPE_TIME_REGEX.search(q_low) and OUT_OF_SCOPE_RANK_REGEX.search(q_low))

    @staticmethod
    def _is_filler_text(text: str) -> bool:
        cleaned = re.sub(r"\s+", " ", (text or "").strip().lower()).rstrip(".!?")
        return not cleaned or cleaned in FORCE_ANSWER_FILLER_PHRASES

    def _has_explicit_drug(self, normalized_text: str) -> bool:
        if not self.query_processor.drug_regex:
            return False
        return bool(self.query_processor.drug_regex.search(normalized_text))

    def _is_factual_or_guideline_query(self, normalized_text: str) -> bool:
        low = normalized_text.lower()
        if GUIDELINE_INTENT_REGEX.search(low):
            return True
        if self._has_explicit_drug(normalized_text) and DRUG_PROPERTY_INTENT_REGEX.search(low):
            return True
        return False

    def _is_ultra_vague(self, normalized_text: str) -> bool:
        if self._has_explicit_drug(normalized_text):
            return False
        if CONCRETE_SYMPTOM_REGEX.search(normalized_text):
            return False
        return True

    def _is_new_unrelated_topic(self, normalized_raw: str, session: ClarificationSession) -> bool:
        """Phát hiện khi người dùng đang ở giữa luồng hỏi lại nhưng chuyển hẳn sang chủ đề y khoa mới."""
        if not session.pending_clarification or not normalized_raw:
            return False
        if self._is_factual_or_guideline_query(normalized_raw):
            return True
        if self._is_out_of_scope_trend(normalized_raw):
            return True

        # Nếu lượt mới là một câu hỏi đầy đủ với nhóm triệu chứng hoàn toàn khác
        if STANDALONE_QUESTION_CUE_REGEX.search(normalized_raw) and CONCRETE_SYMPTOM_REGEX.search(normalized_raw):
            new_sym = self.query_processor.match_triage_symptom_group(normalized_raw)
            new_gid = new_sym.get("symptom_group_id", "")
            old_gid = session.symptom_group_id
            if (
                old_gid
                and old_gid != "SYM_14_GENERAL_MEDICATION_INQUIRY"
                and new_gid
                and new_gid != "SYM_14_GENERAL_MEDICATION_INQUIRY"
                and new_gid != old_gid
            ):
                # Kiểm tra thêm xem câu mới có nhắc lại từ khóa của nhóm cũ không
                old_orig_norm = normalize_unsigned_vietnamese(session.original_query).lower()
                raw_low = normalized_raw.lower()
                old_tokens = set(re.findall(r"[a-zà-ỹ]{3,}", old_orig_norm))
                shared = [t for t in old_tokens if t in raw_low and t not in {"tôi", "bị", "thuốc", "đau", "hỏi", "bệnh", "làm", "sao", "nên", "uống"}]
                if not shared:
                    return True
        return False

    @staticmethod
    def _extract_profile_context(user_profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Trích xuất các trường hữu ích từ hồ sơ sức khỏe người dùng (khi chưa bỏ qua hồ sơ)."""
        if not user_profile or user_profile.get("skipped_profile"):
            return {}
        info: Dict[str, Any] = {}
        age = user_profile.get("age")
        if age is not None and str(age).strip() != "":
            info["age"] = age
        gender = (user_profile.get("gender") or "").strip()
        if gender:
            info["gender"] = gender
        preg = (user_profile.get("pregnancy_status") or "").strip()
        if preg and preg.lower() not in {"không", "khong", "none", "n/a"}:
            info["pregnancy_status"] = preg
        cond = (user_profile.get("underlying_conditions") or "").strip()
        if cond and cond.lower() not in {"không", "khong", "không có", "none", "n/a"}:
            info["underlying_conditions"] = cond
        return info

    def _extract_slots(
        self,
        normalized_text: str,
        user_profile: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Phát hiện 4 nhóm thông tin lâm sàng cốt lõi từ nội dung hội thoại & hồ sơ người dùng."""
        slots: Dict[str, Any] = {}
        is_child_query = bool(CHILD_SUBJECT_REGEX.search(normalized_text))

        m_onset = SLOT_ONSET_REGEX.search(normalized_text)
        if m_onset:
            slots["onset_duration"] = m_onset.group(0).strip()

        m_loc = SLOT_LOCATION_QUALITY_REGEX.search(normalized_text)
        if m_loc:
            slots["location_or_quality"] = m_loc.group(0).strip()

        m_sev = SLOT_SEVERITY_ASSOCIATED_REGEX.search(normalized_text)
        if m_sev:
            slots["severity_or_associated"] = m_sev.group(0).strip()

        if is_child_query:
            # Nếu đang hỏi cho trẻ nhỏ, KHÔNG dùng hồ sơ người lớn thay cho tuổi/cân nặng của trẻ
            m_child = SLOT_CHILD_CONTEXT_REGEX.search(normalized_text)
            if m_child:
                slots["patient_context"] = m_child.group(0).strip()
        else:
            m_ctx = SLOT_PATIENT_CONTEXT_REGEX.search(normalized_text)
            if m_ctx:
                slots["patient_context"] = m_ctx.group(0).strip()
            else:
                prof_info = self._extract_profile_context(user_profile)
                if prof_info.get("age") or prof_info.get("pregnancy_status") or prof_info.get("underlying_conditions"):
                    slots["patient_context"] = "from_user_profile"

        return slots

    @staticmethod
    def _synthesize_query(original_query: str, turns: List[str]) -> str:
        orig = (original_query or "").strip()
        if not turns:
            return orig
        seen_low = {orig.lower()}
        extras: List[str] = []
        for t in turns:
            clean_t = (t or "").strip()
            if not clean_t:
                continue
            low_t = clean_t.lower()
            if low_t in seen_low:
                continue
            seen_low.add(low_t)
            extras.append(clean_t)
        if not extras:
            return orig
        sep = "" if orig.endswith((".", "?", "!")) else "."
        return f"{orig}{sep} Thông tin bổ sung: {'; '.join(extras)}"

    def _select_questions(
        self,
        symptom_group_id: str,
        normalized_text: str,
        collected_slots: Dict[str, Any],
        asked_slots: List[str],
        is_ultra_vague: bool,
        is_child_query: bool,
    ) -> List[Dict[str, Any]]:
        if is_ultra_vague:
            if MEDICATION_ASK_REGEX.search(normalized_text):
                pool = list(MEDICATION_VAGUE_QUESTIONS)
            else:
                pool = list(ULTRA_VAGUE_QUESTIONS)
        else:
            pool = list(
                SYMPTOM_CLARIFY_TEMPLATES.get(
                    symptom_group_id,
                    SYMPTOM_CLARIFY_TEMPLATES["SYM_14_GENERAL_MEDICATION_INQUIRY"],
                )
            )
            # Nếu là câu hỏi cho trẻ em ở nhóm khác SYM_12 mà chưa có tuổi/cân nặng của bé, ưu tiên hỏi tuổi/cân nặng bé
            if is_child_query and symptom_group_id != "SYM_12_PEDIATRIC_CARE" and "patient_context" not in collected_slots:
                pool = [CHILD_PATIENT_CONTEXT_QUESTION] + [q for q in pool if q["slot"] != "patient_context"]

        # Lọc các slot chưa có thông tin và chưa từng hỏi ở vòng trước
        unfilled_unasked = [
            q for q in pool
            if q["slot"] not in collected_slots and q["slot"] not in asked_slots
        ]
        # Nếu vòng 2 đã hết slot chưa hỏi, lấy thêm slot chưa có thông tin
        if len(unfilled_unasked) < 2:
            for q in pool:
                if q["slot"] not in collected_slots and q not in unfilled_unasked:
                    unfilled_unasked.append(q)

        # Đảm bảo tối thiểu 2 câu hỏi nếu còn slot, tối đa 3 câu hỏi
        selected = unfilled_unasked[:3]
        if not selected and pool:
            selected = pool[:2]

        # Trả về bản sao sạch đúng contract {id, slot, text, quick_options}
        return [
            {
                "id": q["id"],
                "slot": q["slot"],
                "text": q["text"],
                "quick_options": list(q["quick_options"]),
            }
            for q in selected
        ]

    # ------------------------------------------------------------------
    # API công khai theo Contract
    # ------------------------------------------------------------------
    def evaluate_turn(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        force_answer: bool = False,
    ) -> Dict[str, Any]:
        raw_query = (query or "").strip()
        session = self.session_store.get_or_create(session_id)
        sid = session.session_id
        norm_raw = normalize_unsigned_vietnamese(raw_query)

        # 0. Kiểm tra chuyển chủ đề mới khi đang có phiên hỏi lại dở dang
        if session.pending_clarification and not force_answer:
            if self._is_new_unrelated_topic(norm_raw, session):
                self.session_store.clear_pending(sid)
                session = self.session_store.get_or_create(sid)

        # Xây dựng nội dung gộp tạm để quét an toàn trước khi cập nhật trạng thái
        should_append_turn = (
            session.pending_clarification
            and bool(raw_query)
            and not (force_answer and self._is_filler_text(raw_query))
            and raw_query.lower() != session.original_query.lower()
        )
        preview_turns = list(session.turns) + ([raw_query] if should_append_turn else [])
        preview_merged = (
            self._synthesize_query(session.original_query, preview_turns)
            if session.pending_clarification and session.original_query
            else raw_query
        )
        norm_merged = normalize_unsigned_vietnamese(preview_merged)

        # BƯỚC 1: CHỐT CHẶN CỜ ĐỎ CẤP CỨU 115 (0ms, LUÔN CHẠY ĐẦU TIÊN)
        # Kiểm tra trên CẢ lượt hiện tại lẫn toàn bộ nội dung gộp (bắt được leo thang ở lượt 2 như "nôn ra máu")
        rf_raw = self.query_processor.check_red_flags(norm_raw) if norm_raw else {"is_emergency": False}
        rf_merged = self.query_processor.check_red_flags(norm_merged) if norm_merged else {"is_emergency": False}
        if rf_raw.get("is_emergency") or rf_merged.get("is_emergency"):
            rf = rf_raw if rf_raw.get("is_emergency") else rf_merged
            q_analysis = self.query_processor.process_query(norm_merged or norm_raw, user_profile=user_profile)
            q_analysis["red_flag_check"] = rf
            cur_round = session.clarification_round
            self.mark_answered(sid)
            return {
                "status": "EMERGENCY_RED_FLAG_115",
                "session_id": sid,
                "query_analysis": q_analysis,
                "red_flag_details": rf,
                "round": cur_round,
                "max_rounds": self.max_rounds,
            }

        # BƯỚC 2: KIỂM TRA PHẠM VI NGOÀI DỮ LIỆU THỜI GIAN THỰC / XU HƯỚNG
        if self._is_out_of_scope_trend(norm_raw):
            q_analysis = self.query_processor.process_query(norm_raw, user_profile=user_profile)
            self.mark_answered(sid)
            return {
                "status": "OUT_OF_SCOPE_TREND",
                "session_id": sid,
                "query_analysis": q_analysis,
                "round": 0,
                "max_rounds": self.max_rounds,
            }

        # Cập nhật dữ liệu phiên hội thoại
        if not session.pending_clarification:
            session.original_query = raw_query
            session.turns = []
            session.clarification_round = 0
            session.collected_slots = {}
            session.asked_slots = []
            session.symptom_group_id = ""
        elif should_append_turn:
            if not session.turns or session.turns[-1].lower() != raw_query.lower():
                session.turns.append(raw_query)

        synthesized_query = self._synthesize_query(session.original_query, session.turns)
        retrieval_query = normalize_unsigned_vietnamese(synthesized_query)
        q_analysis = self.query_processor.process_query(retrieval_query, user_profile=user_profile)

        detected_gid = q_analysis.get("triage_scenario", {}).get(
            "symptom_group_id", "SYM_14_GENERAL_MEDICATION_INQUIRY"
        )
        if (
            session.symptom_group_id
            and session.symptom_group_id != "SYM_14_GENERAL_MEDICATION_INQUIRY"
            and detected_gid == "SYM_14_GENERAL_MEDICATION_INQUIRY"
        ):
            symptom_group_id = session.symptom_group_id
        else:
            symptom_group_id = detected_gid
            session.symptom_group_id = symptom_group_id

        # Trích xuất các slot lâm sàng đã có (từ text + user_profile)
        collected_slots = self._extract_slots(retrieval_query, user_profile)
        session.collected_slots = dict(collected_slots)

        is_ultra_vague = self._is_ultra_vague(retrieval_query)
        is_factual_or_guideline = self._is_factual_or_guideline_query(retrieval_query)
        is_child_query = bool(CHILD_SUBJECT_REGEX.search(retrieval_query))

        # BƯỚC 3: QUYẾT ĐỊNH BỎ QUA HỎI LẠI (READY_FOR_RAG) HAY HỎI THÊM (NEEDS_CLARIFICATION)
        ready_for_rag = False
        if force_answer:
            ready_for_rag = True
        elif session.clarification_round >= self.max_rounds:
            ready_for_rag = True
        elif is_factual_or_guideline:
            ready_for_rag = True
        elif not is_ultra_vague and len(collected_slots) >= 2:
            ready_for_rag = True

        if ready_for_rag:
            session.updated_at = time.time()
            # Làm sạch retrieval_query để loại bỏ cụm chip hành chính ("Thông tin bổ sung:", "Người lớn khỏe mạnh"...)
            # giúp FAISS & BM25 tập trung vào triệu chứng chính, trong khi synthesized_query vẫn giữ đủ ngữ cảnh cho LLM.
            clean_ret_q = re.sub(
                r"(?:Thông tin bổ sung:|Người lớn khỏe mạnh|Mới (?:sốt )?hôm nay\s*\([^)]*\)|"
                r"Uống thuốc hạ sốt có giảm nhiệt|Dưới 1 tuổi\s*\([^)]*\)|Không có dấu hiệu nguy hiểm)",
                " ",
                retrieval_query,
                flags=re.I,
            )
            clean_ret_q = re.sub(r"[;,.]+", " ", clean_ret_q)
            clean_ret_q = re.sub(r"\s+", " ", clean_ret_q).strip() or normalize_unsigned_vietnamese(session.original_query)
            return {
                "status": "READY_FOR_RAG",
                "session_id": sid,
                "query_analysis": q_analysis,
                "round": session.clarification_round,
                "max_rounds": self.max_rounds,
                "synthesized_query": synthesized_query,
                "retrieval_query": clean_ret_q,
                "was_clarified": bool(session.clarification_round > 0 or len(session.turns) > 0),
                "collected_slots": dict(collected_slots),
            }

        # NEEDS_CLARIFICATION
        questions = self._select_questions(
            symptom_group_id=symptom_group_id,
            normalized_text=retrieval_query,
            collected_slots=collected_slots,
            asked_slots=session.asked_slots,
            is_ultra_vague=is_ultra_vague,
            is_child_query=is_child_query,
        )

        session.clarification_round += 1
        session.pending_clarification = True
        for q in questions:
            if q["slot"] not in session.asked_slots:
                session.asked_slots.append(q["slot"])
        session.updated_at = time.time()

        symptom_group_vi = (
            "Thông tin triệu chứng ban đầu"
            if is_ultra_vague and not MEDICATION_ASK_REGEX.search(retrieval_query)
            else SYMPTOM_GROUP_LABELS_VI.get(symptom_group_id, "Tư vấn sức khỏe ban đầu")
        )

        if session.clarification_round == 1:
            if is_ultra_vague:
                intro_message = (
                    "Để hỗ trợ đúng vấn đề bạn đang gặp phải, bạn chọn nhanh triệu chứng hoặc bổ sung thêm vài thông tin ngắn bên dưới nhé:"
                )
            else:
                intro_message = (
                    f"Để tư vấn chính xác và an toàn hơn về tình trạng {symptom_group_vi.lower()}, bạn cho mình biết thêm vài thông tin ngắn nhé:"
                )
        else:
            intro_message = (
                "Cảm ơn bạn đã chia sẻ. Cho mình hỏi thêm một chút nữa để tổng hợp hướng dẫn phù hợp nhất cho bạn:"
            )

        return {
            "status": "NEEDS_CLARIFICATION",
            "session_id": sid,
            "query_analysis": q_analysis,
            "round": session.clarification_round,
            "max_rounds": self.max_rounds,
            "symptom_group_id": symptom_group_id,
            "symptom_group_vi": symptom_group_vi,
            "intro_message": intro_message,
            "questions": questions,
            "allow_force_answer": True,
        }

    def mark_answered(self, session_id: str) -> None:
        """Xóa trạng thái chờ hỏi lại sau khi đã hoàn tất trả lời RAG hoặc cảnh báo 115."""
        self.session_store.clear_pending(session_id)

    def reset_session(self, session_id: str) -> bool:
        """Đặt lại hoàn toàn phiên hội thoại theo session_id."""
        return self.session_store.reset(session_id)

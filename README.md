

# Tinh Chỉnh Mô Hình Qwen2.5-3B Bằng Phương Pháp QLoRA

Dự án này thực hiện tinh chỉnh (fine-tune) mô hình ngôn ngữ lớn `Qwen2.5-3B` trên tập dữ liệu tiếng Việt Alpaca sử dụng kỹ thuật Parameter-Efficient Fine-Tuning (PEFT) với phương pháp QLoRA (Quantized Low-Rank Adaptation). Việc huấn luyện được tối ưu hóa toàn diện bằng thư viện Unsloth (custom CUDA kernels) và TRL SFTTrainer trên hạ tầng GPU Tesla T4.

Mục tiêu chính của dự án là khảo sát, đánh giá sự ảnh hưởng của các mức rank LoRA khác nhau ($r=8$, $r=16$, $r=64$), cũng như các kỹ thuật nâng cao bao gồm tối ưu hóa tất cả các tầng chiếu (Target All Layers) và biến thể DoRA (Weight-Decomposed Low-Rank Adaptation) đối với tài nguyên phần cứng và chất lượng sinh câu tiếng Việt.

---

## Cấu Trúc Thư Mục Dự Án

Chi tiết cấu trúc các tệp tin trong gói tài nguyên huấn luyện:

```
Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/
├── notebooks/
│   └── Lab21_MacPhamThienLong.ipynb       <- Jupyter Notebook chạy huấn luyện và đánh giá trên GPU T4
├── results/
│   ├── rank_experiment_summary.csv        <- Tệp tổng hợp các thông số kỹ thuật và chỉ số kiểm thử
│   ├── qualitative_comparison.csv         <- Bảng so sánh kết quả sinh câu side-by-side thực tế
│   ├── r8/                                <- Thư mục lưu trọng số LoRA adapter (rank = 8)
│   ├── r16/                               <- Thư mục lưu trọng số LoRA adapter (rank = 16)
│   ├── r16_all_layers/                    <- Thư mục lưu trọng số LoRA adapter (tất cả các tầng chiếu)
│   ├── r16_dora/                          <- Thư mục lưu trọng số LoRA adapter (biến thể DoRA)
│   └── r64/                               <- Thư mục lưu trọng số LoRA adapter (rank = 64)
├── reports.md                             <- Bản báo cáo đánh giá chi tiết kết quả thực nghiệm
├── Lab21_Rubric_and_Format.md             <- Tiêu chuẩn đánh giá và định dạng nộp bài của BTC
├── LICENSE                                <- Giấy phép mã nguồn mở dự án (Apache-2.0)
└── README.md                              <- Tài liệu hướng dẫn sử dụng này
```

*Các tệp tin chính có thể truy cập thông qua liên kết cục bộ:*
- [notebooks/Lab21_MacPhamThienLong.ipynb](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/notebooks/Lab21_MacPhamThienLong.ipynb)
- [reports.md](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/reports.md)
- [Lab21_Rubric_and_Format.md](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/Lab21_Rubric_and_Format.md)
- [lab21_lora_t4/rank_experiment_summary.csv](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/lab21_lora_t4/rank_experiment_summary.csv)
- [lab21_lora_t4/qualitative_comparison.csv](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/lab21_lora_t4/qualitative_comparison.csv)

---

## Công Nghệ Sử Dụng

- **Unsloth**: Tích hợp các nhân tính toán CUDA tùy chỉnh giúp tăng tốc độ huấn luyện mô hình lên gấp 2 - 4 lần, đồng thời tiết kiệm hơn 60% dung lượng VRAM.
- **PEFT / LoRA**: Đóng băng trọng số mô hình gốc, nhúng các ma trận cập nhật rank thấp để tối ưu số lượng tham số cần huấn luyện.
- **bitsandbytes**: Thực hiện quantization mô hình nền xuống định dạng 4-bit NormalFloat (NF4) để nạp mô hình lớn vào các GPU nhỏ như Tesla T4.
- **TRL**: Sử dụng lớp huấn luyện chuyên dụng `SFTTrainer` cho quy trình Supervised Fine-Tuning.

---

## Hướng Dẫn Cài Đặt và Cấu Hình

### Yêu Cầu Hệ Thống

- **Hệ điều hành**: Windows hoặc Linux (hỗ trợ CUDA)
- **GPU**:Tesla T4 (16 GB VRAM) hoặc các GPU thế hệ mới hơn (L4, A100, RTX 30xx/40xx)
- **Python**: Phiên bản 3.10 trở lên

### Tiến Trình Cài Đặt Thư Viện

Chạy các lệnh cài đặt sau trong môi trường ảo:

```bash
# Nâng cấp pip lên phiên bản mới nhất
pip install --upgrade pip

# Cài đặt Unsloth phiên bản Colab/Linux tối ưu hóa
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Cài đặt các thư viện PEFT, Accelerate, Bitsandbytes và TRL phù hợp
pip install --no-deps "trl>=0.12,<0.16" peft accelerate bitsandbytes

# Cài đặt các thư viện bổ sung cho xử lý dữ liệu và vẽ biểu đồ
pip install datasets matplotlib seaborn pandas
```

---

## Tập Dữ Liệu Huấn Luyện

Dự án sử dụng một tập dữ liệu con gồm 200 mẫu được trích xuất từ tập `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`.

- Dữ liệu được định dạng theo cấu trúc mẫu Alpaca tiêu chuẩn:
  ```json
  {
    "instruction": "Yêu cầu hành động của người dùng.",
    "input": "Ngữ cảnh hoặc dữ liệu đầu vào bổ sung (nếu có).",
    "output": "Phản hồi chuẩn xác từ trợ lý ngôn ngữ."
  }
  ```
- Dữ liệu huấn luyện được chuẩn hóa độ dài token thông qua phân tích p95 thực tế đạt 562 tokens và được cấu hình giới hạn tối đa `max_seq_length = 1024`.
- Phân chia dữ liệu theo tỷ lệ ngẫu nhiên 90% cho huấn luyện (180 mẫu) và 10% cho đánh giá (20 mẫu).

---

## Tổng Hợp Kết Quả Thực Nghiệm

Dưới đây là bảng so sánh hiệu năng thu được sau khi hoàn thành huấn luyện 5 phiên độc lập trên cùng một tập dữ liệu gốc với cấu hình 3 Epochs, Cosine Learning Rate Schedule ($2\times10^{-4}$):

| Cấu hình thử nghiệm | Rank ($r$) | Alpha ($\alpha$) | Tham số huấn luyện | Thời gian huấn luyện | Tiêu thụ VRAM đỉnh | Eval Loss | Perplexity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **r=8 Baseline** | 8 | 16 | 1.84M | 3.75 phút | 10.80 GB | 1.5577 | 4.7479 |
| **r=16 Baseline** | 16 | 32 | 3.69M | 3.77 phút | **8.72 GB** | 1.5161 | 4.5544 |
| **r=16 Target All Layers** | 16 | 32 | **29.93M** | 4.50 phút | 10.56 GB | 1.4948 | 4.4586 |
| **r=16 DoRA Variant** | 16 | 32 | 3.77M | 4.38 phút | 11.50 GB | 1.5162 | 4.5547 |
| **r=64 Baseline** | 64 | 128 | 14.75M | 3.80 phút | 11.58 GB | **1.4768** | **4.3790** |

*Để xem các phân tích chi tiết sâu hơn về mặt kỹ thuật, vui lòng tham khảo tệp báo cáo [reports.md](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/reports.md).*

---

## Hướng Dẫn Suy Luận Với Adapter Đã Huấn Luyện

Đoạn mã mẫu sau đây hướng dẫn cách nạp mô hình gốc kết hợp với tệp trọng số LoRA Adapter (phiên bản r=16 Baseline) để thực hiện sinh phản hồi nhanh bằng thư viện Unsloth:

```python
from unsloth import FastLanguageModel
import torch

MODEL_NAME = "unsloth/Qwen2.5-3B-bnb-4bit"
ADAPTER_PATH = "./lab21_lora_t4/r16" # Đường dẫn tới thư mục chứa tệp adapter_config.json
MAX_SEQ_LENGTH = 1024

# 1. Nạp mô hình gốc và tokenizer với cấu hình tối ưu hóa 4-bit
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

# 2. Áp dụng tệp trọng số LoRA adapter đã được tinh chỉnh
model = FastLanguageModel.for_inference(model)
model.load_adapter(ADAPTER_PATH)

# 3. Chuẩn bị mẫu nhập dữ liệu theo khuôn mẫu Alpaca tiếng Việt
ALPACA_TEMPLATE = """### Instruction:
{instruction}

### Response:
"""

prompt = ALPACA_TEMPLATE.format(
    instruction="Giải thích khái niệm machine learning cho người mới bắt đầu."
)

# 4. Mã hóa đầu vào và thực hiện sinh văn bản
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(
    **inputs, 
    max_new_tokens=150, 
    use_cache=True,
    temperature=0.7,
    top_p=0.9
)

# 5. Giải mã và hiển thị kết quả
response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
print(response[len(prompt):])
```

---

## Các Mô Hình Adapter Trên Hugging Face

Các tệp trọng số LoRA adapter đã tinh chỉnh tương ứng với từng cấu hình thử nghiệm được lưu trữ đầy đủ tại Hugging Face Hub:
- **Baseline (r=8)**: [dragonstorm123/qwen2.5-3b-vi-lab21-r8](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r8)
- **Baseline (r=16)**: [dragonstorm123/qwen2.5-3b-vi-lab21-r16](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16)
- **Target All Layers (r=16)**: [dragonstorm123/qwen2.5-3b-vi-lab21-r16-all-layers](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16-all-layers)
- **DoRA Variant (r=16)**: [dragonstorm123/qwen2.5-3b-vi-lab21-r16-dora](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16-dora)
- **Baseline (r=64)**: [dragonstorm123/qwen2.5-3b-vi-lab21-r64](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r64)

---

## Người thực hiện

- **Họ và tên**: Mạc Phạm Thiên Long - 2A202600384

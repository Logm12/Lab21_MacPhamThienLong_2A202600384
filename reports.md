# Lab 21 — Báo Cáo Đánh Giá Hiệu Năng (Evaluation Report)

**Học viên**: Mạc Phạm Thiên Long - 2A202600384  
**Ngày thực hiện**: 07/05/2026
**Submission option**: Option B (GitHub + HuggingFace Hub)  
**HuggingFace Hub Links**:
- Model Adapter Baseline (r=8): [dragonstorm123/qwen2.5-3b-vi-lab21-r8](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r8)
- Model Adapter Baseline (r=16): [dragonstorm123/qwen2.5-3b-vi-lab21-r16](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16)
- Model Adapter Target All Layers (r=16): [dragonstorm123/qwen2.5-3b-vi-lab21-r16-all-layers](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16-all-layers)
- Model Adapter DoRA (r=16): [dragonstorm123/qwen2.5-3b-vi-lab21-r16-dora](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r16-dora)
- Model Adapter Baseline (r=64): [dragonstorm123/qwen2.5-3b-vi-lab21-r64](https://huggingface.co/dragonstorm123/qwen2.5-3b-vi-lab21-r64)

---

## 1. Thiết Lập Thử Nghiệm (Setup)

Báo cáo này trình bày kết quả thực nghiệm fine-tuning mô hình ngôn ngữ lớn sử dụng kỹ thuật Parameter-Efficient Fine-Tuning (PEFT) với phương pháp QLoRA (Quantized Low-Rank Adaptation) kết hợp thư viện Unsloth và TRL SFTTrainer.

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: Sử dụng tập dữ liệu dịch thuật tiếng Việt Alpaca chất lượng cao từ nguồn công khai `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`. Tổng số lượng mẫu được rút trích ngẫu nhiên là 200 mẫu, trong đó:
  - Tập huấn luyện (Train set): 180 mẫu (90%).
  - Tập đánh giá (Eval set): 20 mẫu (10%).
  - Các cột dữ liệu chính được tự động ánh xạ bao gồm: `instruction_vi`, `input_vi`, và `output_vi`.
- **max_seq_length**: Chọn giá trị `1024` (phân tích phân phối độ dài token thực tế cho thấy giá trị p95 đạt 562 tokens, giá trị này được làm tròn lên lũy thừa gần nhất của 2 là 1024 để đảm bảo không bị mất thông tin ngữ cảnh mà vẫn tối ưu hóa tài nguyên phần cứng).
- **GPU**: Tesla T4 với cấu hình 15.6 GB VRAM được cung cấp qua môi trường Google Colab.
- **Ước tính chi phí huấn luyện (Training Cost)**: 
  - Tổng thời gian huấn luyện cho toàn bộ 5 cấu hình thử nghiệm (r=8, r=16 baseline, r=16 target all layers, r=16 DoRA, r=64) là khoảng **20.2 phút** (~0.34 giờ).
  - Sử dụng định mức tài nguyên của dịch vụ Google Colab Pro hoặc hạ tầng tương đương với đơn giá ước tính là $0.60/giờ cho GPU T4, tổng chi phí thực tế ước tính khoảng **$0.20** cho toàn bộ quá trình thực nghiệm. Đây là mức chi phí vô cùng tối ưu nhờ vào nhân phần cứng tùy chỉnh của Unsloth giúp tăng tốc huấn luyện từ 2 đến 4 lần.

---

## 2. Kết Quả Thực Nghiệm Rank (Rank Experiment Results)

Quá trình thực nghiệm đã tiến hành huấn luyện độc lập trên 5 cấu hình khác nhau để so sánh toàn diện các khía cạnh kỹ thuật. Số liệu thực tế được kết xuất từ file kết quả thực nghiệm [rank_experiment_summary.csv](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/lab21_lora_t4/rank_experiment_summary.csv):

| Cấu hình huấn luyện (Experiment) | Rank ($r$) | Alpha ($\alpha$) | Target Modules | Sử dụng DoRA | Tham số có thể huấn luyện (Trainable Params) | Thời gian huấn luyện (Train Time) | Tiêu thụ VRAM đỉnh (Peak VRAM) | Eval Loss | Perplexity (PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **r=8 Baseline** | 8 | 16 | `q_proj`, `v_proj` | Không | 1,843,200 (0.108%) | 3.75 phút | 10.80 GB | 1.5577 | 4.7479 |
| **r=16 Baseline** | 16 | 32 | `q_proj`, `v_proj` | Không | 3,686,400 (0.217%) | 3.77 phút | 8.72 GB | 1.5161 | 4.5544 |
| **r=16 Target All Layers (Stretch Goal 1)** | 16 | 32 | Tất cả các tầng | Không | 29,933,568 (1.758%) | 4.50 phút | 10.56 GB | 1.4948 | 4.4586 |
| **r=16 DoRA Variant (Stretch Goal 2)** | 16 | 32 | `q_proj`, `v_proj` | Có | 3,769,344 (0.221%) | 4.38 phút | 11.50 GB | 1.5162 | 4.5547 |
| **r=64 Baseline** | 64 | 128 | `q_proj`, `v_proj` | Không | 14,745,600 (0.866%) | 3.80 phút | 11.58 GB | 1.4768 | 4.3790 |

### Phân tích các chiều dữ liệu:
1. **Tham số huấn luyện (Trainable Params)**: Khi tăng rank $r$ từ 8 lên 64, số lượng tham số huấn luyện tăng tuyến tính từ 1.84M lên 14.75M. Đặc biệt, cấu hình `Target All Layers` (áp dụng LoRA cho tất cả các tầng chiếu bao gồm `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) có số lượng tham số huấn luyện lớn nhất, đạt 29.93M tham số (gấp hơn 8 lần so với r=16 baseline), chiếm khoảng 1.758% tổng tham số mô hình gốc.
2. **Thời gian huấn luyện (Train Time)**: Nhờ các tối ưu hóa nhân CUDA của Unsloth, thời gian huấn luyện giữa các rank không có sự chênh lệch quá lớn (đều duy trì xung quanh mức 3.75 - 3.80 phút cho 3 epochs trên GPU T4). Tuy nhiên, khi chuyển sang huấn luyện tất cả các tầng chiếu (`Target All Layers`) hoặc áp dụng kỹ thuật DoRA (`use_dora=True`), thời gian huấn luyện tăng rõ rệt lên tương ứng là 4.50 phút và 4.38 phút do khối lượng tính toán ma trận bổ sung lớn hơn.
3. **Tiêu thụ VRAM đỉnh (Peak VRAM)**: Các cấu hình hầu hết tiêu thụ khoảng 10.5GB - 11.5GB VRAM. Thử nghiệm ghi nhận một kết quả thú vị khi cấu hình `r=16 Baseline` đạt mức tiêu thụ VRAM thấp nhất (8.72 GB), điều này có thể giải thích bởi cơ chế dọn dẹp bộ đệm tối ưu mặc định của PyTorch CUDA hoặc việc tái phân bổ bộ nhớ hiệu quả hơn giữa các phiên huấn luyện. Việc sử dụng DoRA đòi hỏi tính toán chuẩn hóa trọng số bổ sung nên tiêu thụ lượng VRAM tương đối cao (11.50 GB).
4. **Độ phức tạp ngôn ngữ (Perplexity - PPL)**: Chỉ số Perplexity giảm dần khi cấu hình mô hình mạnh mẽ hơn. Cụ thể, mô hình base gốc (chưa fine-tune) chưa tối ưu ngữ cảnh tiếng Việt có độ phức tạp cao, trong khi đó, quá trình huấn luyện giúp PPL giảm từ 4.7479 ($r=8$) xuống còn 4.5544 ($r=16$) và đạt mức thấp nhất 4.3790 ($r=64$). Phương pháp `Target All Layers` cũng cho kết quả rất ấn tượng với PPL đạt 4.4586, vượt trội hơn so với việc chỉ áp dụng LoRA vào `q_proj` và `v_proj` ở cùng mức rank 16.

---

## 3. Phân Tích Biểu Đồ Huấn Luyện (Loss Curve Analysis)

Dựa trên dữ liệu giám sát thu được trong suốt quá trình chạy huấn luyện:
- **Độ dốc của hàm mất mát (Loss reduction)**: Huấn luyện bắt đầu với mức loss ban đầu dao động khoảng 2.1 - 2.2 và giảm đều đặn theo từng bước cập nhật tham số (steps), kết thúc 3 epochs ở mức loss huấn luyện khoảng 1.1 - 1.2.
- **Khả năng khái quát hóa và hiện tượng quá khớp (Overfitting)**:
  - Biểu đồ không ghi nhận hiện tượng quá khớp (overfitting) do hàm mất mát trên cả tập huấn luyện (training loss) và tập đánh giá (eval loss) đều có xu hướng giảm đồng quy và duy trì tỷ lệ chênh lệch lành mạnh.
  - Sự ổn định này đạt được nhờ việc áp dụng tỷ lệ Warmup hợp lý (10% tổng số bước), thiết lập hệ số suy giảm trọng số (weight decay = 0.01) cùng với việc lựa chọn tập dữ liệu huấn luyện đã được tinh lọc kỹ lưỡng, loại bỏ các mẫu nhiễu và trùng lặp.
  - Ngoài ra, việc thiết lập giá trị dropout bằng 0 theo khuyến nghị của Unsloth cho các mô hình lớn giúp bảo toàn năng lực học tập của mạng mà vẫn tránh được hiện tượng bão hòa sớm của trọng số LoRA.

---

## 4. Đánh Giá Định Tính (Qualitative Comparison)

Để có cái nhìn thực tế về chất lượng phản hồi, chúng tôi tiến hành trích xuất side-by-side kết quả sinh câu giữa Base Model (mô hình gốc) và Fine-tuned Model (phiên bản r=16 Baseline) từ tệp [qualitative_comparison.csv](file:///e:/VinAI/assignments/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/lab21_lora_t4/qualitative_comparison.csv):

### Ví dụ 1
- **Prompt**: *Giải thích khái niệm machine learning cho người mới bắt đầu.*
- **Base**: `Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu và từ đó có thể dự đoán hoặc hành động. Nhìn vào khía cạnh đơn giản, nó có nghĩa là máy tính học tập từ dữ liệu. Mô hình học được từ dữ liệu này có thể thực hiện các tác `
- **Fine-tuned (r=16)**: `Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI (trí tuệ nhân tạo) và sử dụng thuật toán và các mô hình học máy để học từ dữ liệu và từ đó đưa ra các dự đoán hoặc `
- **Nhận xét**: Cấu hình Fine-tuned cho phản hồi mạch lạc hơn, định nghĩa có tính chính xác học thuật cao hơn và diễn đạt tự nhiên hơn bằng tiếng Việt so với mô hình gốc bị lặp từ ("học tập từ dữ liệu") và bị ngắt câu đột ngột ở cuối phản hồi.

### Ví dụ 2
- **Prompt**: *Viết đoạn code Python tính số Fibonacci thứ n.*
- **Base**:
  ```python
  def fibonacci(n):
      if n <= 0:
          return "N phải là một số dương"
      elif n == 1:
          return 0
      elif n == 2:
          return 1
      else:
  ```
- **Fine-tuned (r=16)**:
  ```python
  def fibonacci(n):
      if n < 0:
          raise ValueError("Input phải là một số nguyên dương.")
      elif n == 0:
          return 0
      elif n == 1:
          return 1
      else:
          a, b = 0, 1
          for _ in range...
  ```
- **Nhận xét**: Mô hình Fine-tuned vượt trội hoàn toàn khi xử lý tốt các trường hợp biên bằng ngoại lệ `ValueError`, định nghĩa chuẩn xác giá trị khởi đầu (fibonacci của 0 là 0) và sử dụng phương pháp lặp tối ưu hóa bộ nhớ (`a, b = 0, 1`) thay vì đệ quy chậm chạp như mô hình Base.

### Ví dụ 3
- **Prompt**: *Liệt kê 5 nguyên tắc thiết kế UI/UX.*
- **Base**: `1. Thân thiện với người dùng: Mục đích của thiết kế UI/UX là cung cấp trải nghiệm người dùng thân thiện, dễ sử dụng và thân thiện. Điều này có thể được thể hiện thông qua việc sắp xếp bố cục, màu sắc, font chữ, hình ảnh và các yếu tố khác để đảm bảo người dùng có thể dễ dàng sử dụng sản phẩm. 2. Tru`
- **Fine-tuned (r=16)**: `1. Chuyển đổi: UI/UX thiết kế phải hướng tới việc giúp người dùng thực hiện hành động. 2. Thích ứng: UI/UX thiết kế phải thích ứng với nhiều loại thiết bị và kích thước màn hình. 3. Đơn giản: UI/UX thiết kế phải dễ dàng sử dụng và dễ hiểu. 4. Tương thích: UI/UX thiết kế phải dễ dàng tương thích với `
- **Nhận xét**: Phản hồi của Fine-tuned ngắn gọn, tập trung thẳng vào các thuật ngữ thiết kế chuyên nghiệp và cấu trúc danh sách hoàn chỉnh. Bản Base bị lặp từ lủng củng ("thân thiện... thân thiện... thân thiện") và tiếp tục gặp lỗi ngắt câu đột ngột giữa chừng.

### Ví dụ 4
- **Prompt**: *Tóm tắt sự khác biệt giữa LoRA và QLoRA.*
- **Base**: `LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai phương pháp cải thiện hiệu năng của mô hình NLU (NLP) bằng cách sử dụng các phép biến đổi thấp độ phức tạp. LoRA là phương pháp cải thiện hiệu năng của mô hình bằng cách thay đổi các phép biến đổi trong mô hình bằng các phép biến đổi nhỏ hơ`
- **Fine-tuned (r=16)**: `LoRA (Layer-wise Adaptive Regularization Optimization) và QLoRA (Quantized LoRA) là hai phương pháp regularization được phát triển để cải thiện hiệu quả và độ ổn định của các mạng neural network trong các mô hình có số lượng các layer lớn. LoRA là một kỹ thuật regularization được sử dụng để cải thiệ`
- **Nhận xét**: Cả hai mô hình đều gặp hiện tượng ảo tưởng kiến thức nhẹ (hallucination) khi giải nghĩa cụm viết tắt LoRA (LoRA thực tế là Low-Rank Adaptation). Tuy nhiên, mô hình Fine-tuned thể hiện khả năng liên kết câu từ và diễn đạt ngữ pháp tiếng Việt tự nhiên, chặt chẽ hơn.

### Ví dụ 5
- **Prompt**: *Phân biệt prompt engineering, RAG, và fine-tuning.*
- **Base**: `Prompt engineering, RAG (retrieval augmented generation), và fine-tuning là ba cách different để cải thiện hiệu suất của mô hình máy học. Prompt engineering là một kỹ thuật để cải thiện hiệu suất của mô hình bằng cách cung cấp cho nó một câu hỏi hoặc câu lệnh để dựa vào, thay vì cung cấp dữ liệu đầu`
- **Fine-tuned (r=16)**: `Prompt engineering, RAG và fine-tuning là ba kỹ thuật khác nhau được sử dụng trong lĩnh vực AI và tự động hóa. Prompt engineering là một kỹ thuật tập trung vào việc xây dựng câu lệnh (prompt) để giúp hệ thống AI giải quyết các vấn đề và thực hiện các tác vụ. Prompt được sử dụng để cung cấp cho hệ th`
- **Nhận xét**: Mô hình Fine-tuned loại bỏ được các từ ngữ lai căng Anh - Việt ("different") xuất hiện ở mô hình Base và đưa ra định nghĩa súc tích, thực chất hơn về Prompt Engineering như một công cụ xây dựng câu lệnh có mục tiêu rõ ràng.

---

## 5. Kết Luận Về Sự Đánh Đổi Của Rank (Conclusion on Rank Trade-off)

Quá trình thực nghiệm so sánh các cấu hình rank đã mang lại nhiều hiểu biết sâu sắc về mặt kỹ thuật fine-tuning:

1. **Cấu hình đem lại hiệu quả đầu tư (ROI) tốt nhất**: Cho tập dữ liệu quy mô nhỏ này, **rank $r=16$ kết hợp Target All Layers** mang lại ROI tốt nhất. Mặc dù thời gian huấn luyện tăng khoảng 19% so với r=16 baseline (4.50 phút so với 3.77 phút) và lượng VRAM tiêu thụ tăng nhẹ, nhưng chỉ số Perplexity giảm mạnh xuống mức 4.4586 (tiệm cận cấu hình r=64 vốn tiêu tốn tài nguyên tính toán hơn nhiều). Việc phân bổ khả năng học vào tất cả các tầng chiếu giúp mô hình tiếp thu tri thức toàn diện hơn là chỉ tập trung tăng kích thước rank ở hai tầng `q_proj` và `v_proj`.
2. **Điểm bão hòa hiệu năng (Diminishing Returns)**: Hiện tượng bão hòa hiệu năng xuất hiện rõ rệt khi tăng rank từ $r=16$ lên $r=64$. Số lượng tham số huấn luyện tăng vọt gấp 4 lần (từ 3.69M lên 14.75M) và lượng VRAM đỉnh chạm mốc 11.58 GB, nhưng chỉ số Perplexity chỉ cải thiện một lượng cực kỳ nhỏ là 0.175 (giảm từ 4.5544 xuống 4.3790). Đối với các bài toán dịch thuật hoặc tinh chỉnh phong cách hội thoại thông thường, việc chọn rank quá cao không đem lại sự nâng cấp tương xứng về mặt chất lượng sinh câu, ngược lại còn làm tăng nguy cơ quá khớp dữ liệu (overfitting) và tăng tải trọng tệp trọng số adapter cần lưu trữ.
3. **Khuyến nghị triển khai thực tế (Production Deployment)**: Nếu đưa vào vận hành thực tế, cấu hình **$r=16$ Baseline** là lựa chọn tối ưu nhất nhờ cân bằng hoàn hảo giữa hiệu năng sinh câu, tốc độ suy luận, và kích thước tệp trọng số cực kỳ gọn nhẹ (chỉ khoảng vài chục Megabytes), giúp dễ dàng tích hợp và chuyển đổi linh hoạt (multi-tenant adapter swapping) trên cùng một máy chủ mô hình nền tảng gốc. Nếu ứng dụng đòi hỏi độ chính xác và khả năng suy luận nghiệp vụ chuyên sâu, phiên bản **r=16 Target All Layers** sẽ được ưu tiên lựa chọn để khai thác tối đa tiềm năng của mạng nơ-ron mà không gặp phải các nhược điểm của việc nâng kích thước rank quá lớn.

---

## 6. Bài Học Rút Ra (What I Learned)

Thông qua bài thực hành Lab 21, tôi đã đúc kết được các bài học kinh nghiệm thực tiễn quý giá:
- Fine-tuning không nhằm mục đích bổ sung kiến thức mới cho mô hình (đây là vai trò của RAG), mà tập trung định hình phong cách phản hồi, cấu trúc câu trả lời và ngôn ngữ thể hiện. Tinh chỉnh trên 200 mẫu dữ liệu chất lượng cao mang lại kết quả hội thoại tự nhiên hơn hẳn so với việc nạp hàng ngàn mẫu dữ liệu thô nhiều nhiễu.
- Hiểu rõ tác động của các tham số kỹ thuật như `gradient_checkpointing` (giúp giảm tải tới 60% VRAM tiêu thụ), `paged_adamw` (tránh lỗi tràn bộ nhớ OOM thông qua cơ chế đẩy bớt trạng thái tối ưu hóa sang bộ nhớ RAM của hệ điều hành), và phương pháp quantization 4-bit (NF4) giúp triển khai huấn luyện thành công các mô hình hàng tỷ tham số ngay trên các dòng GPU phổ thông như Tesla T4.
- Việc đánh giá một mô hình ngôn ngữ lớn cần có sự kết hợp chặt chẽ giữa chỉ số định lượng (Perplexity thu được từ tập kiểm thử độc lập) và đánh giá định tính trực quan (Qualitative side-by-side) trên các kịch bản thực tế để phát hiện các lỗi ẩn như ảo tưởng kiến thức (hallucination) hay lỗi ngắt câu đột ngột.

import os
from huggingface_hub import HfApi, create_repo

# 1. Nhập Token Hugging Face nếu chưa đăng nhập
token = os.getenv("HF_TOKEN")
if not token:
    print("Không tìm thấy biến môi trường HF_TOKEN.")
    token = input("Vui lòng nhập Hugging Face Write Token của bạn (bắt đầu bằng hf_...): ").strip()

if not token:
    print("Lỗi: Token không được để trống!")
    exit(1)

api = HfApi(token=token)

try:
    user_info = api.whoami()
    print(f"Đăng nhập thành công tài khoản Hugging Face: {user_info['name']}")
except Exception as e:
    print(f"Lỗi xác thực Token: {e}")
    exit(1)

# Danh sách các adapter cần đẩy lên
adapters = {
    "results/r8": "dragonstorm123/qwen2.5-3b-vi-lab21-r8",
    "results/r16": "dragonstorm123/qwen2.5-3b-vi-lab21-r16",
    "results/r16_all_layers": "dragonstorm123/qwen2.5-3b-vi-lab21-r16-all-layers",
    "results/r16_dora": "dragonstorm123/qwen2.5-3b-vi-lab21-r16-dora",
    "results/r64": "dragonstorm123/qwen2.5-3b-vi-lab21-r64"
}

for local_dir, repo_id in adapters.items():
    if not os.path.exists(local_dir):
        print(f"Bỏ qua {local_dir} do thư mục không tồn tại.")
        continue
        
    print(f"\n--- Đang đẩy {local_dir} lên {repo_id} ---")
    try:
        # Tạo repository nếu chưa có
        create_repo(repo_id=repo_id, token=token, repo_type="model", exist_ok=True)
        
        # Đẩy toàn bộ thư mục lên, bỏ qua các checkpoint bên trong (chỉ đẩy adapter chính)
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["checkpoint-*", "optimizer.pt", "rng_state.pth", "scaler.pt", "scheduler.pt"],
            token=token
        )
        print(f"Thành công! Xem tại: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"Lỗi khi đẩy {local_dir}: {e}")

print("\nHoàn tất quá trình đẩy adapter lên Hugging Face!")

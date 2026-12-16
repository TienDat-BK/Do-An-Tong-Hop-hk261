# Train SANA VTON trên Google Colab

`config.yaml` chọn dữ liệu, thư mục lưu kết quả và các tùy chọn của lượt chạy. `train.py` đọc file đó rồi gọi `python -m sana_vton.train`. Cấu hình kiến trúc và các tham số như LoRA, stream embedding, learning rate, seed, gradient checkpointing và chu kỳ lưu checkpoint nằm trong `sana_vton/configs`.

## Chuẩn bị trên Colab

Chọn GPU trong phần cài đặt runtime và mở repo trong Colab. Nếu dùng Google Drive cho dữ liệu hoặc checkpoint, chạy cell sau. [Hướng dẫn mount Google Drive của Colab](https://colab.research.google.com/notebooks/io.ipynb)

```python
from google.colab import drive

drive.mount("/content/drive")
```

Trong notebook, chuyển đến thư mục gốc repo và cài dependencies bằng các lệnh dưới đây. [Hướng dẫn runtime của Colab](https://research.google.com/colaboratory/faq.html)

```python
%cd /content/Do-An-Tong-Hop-hk261
%pip install -r sana_vton/requirements.txt
```

Mẫu `config.yaml` dùng cache đầy đủ 1.000 bộ ảnh CURVTON và để `train.limit: null` để trainer lấy mẫu trên toàn bộ cache. Upload file `sana_vton/data/curvton_easy_upper1000_512x1024/latent_cache.h5` lên đường dẫn `data.latent_cache` trên Drive hoặc sửa đường dẫn đó. Trường này cũng nhận URL trả trực tiếp file HDF5. Khi dùng URL, launcher tải file một lần vào `data.download_dir` trong runtime. Với link chia sẻ Google Drive, dùng đường dẫn của file sau khi mount.

`init_from: null` bắt đầu ở step 0 với backbone SANA pretrained, LoRA mới và learnable stream embedding. [Model config CURVTON 1.000 ảnh](../sana_vton/configs/sana_600m_512x1024_vton_curvton1000.yaml) đặt mặc định 500 step, batch size 3 và attention loss weight 3.0.

Nếu train từ ảnh, đặt `data.latent_cache: null` và điền `data.manifest` bằng đường dẫn CSV. Các đường dẫn ảnh tương đối trong CSV được tính từ thư mục chứa CSV. Khi bật attention loss, CSV cần thêm cột `edit_mask`, hoặc HDF5 cần chứa `edit_mask`.

## Chạy train

```python
!python collab/train.py --dry-run
!python collab/train.py
```

Có thể đổi `train.max_steps`, `train.batch_size`, `train.limit`, `train.device`, `train.progress`, `train.no_compile`, ba kích thước ảnh và tùy chọn attention loss trong YAML. Các giá trị `null` kế thừa model config hoặc mặc định của trainer. Dùng `--run-config` để chọn một file cấu hình chạy khác. Đặt tham số CLI của trainer sau `--` để ghi đè cho một lần chạy.

Đặt `train.learning_rate` trong YAML hoặc truyền `--learning-rate 2e-5` (viết tắt `--lr 2e-5`) sau `--`. Cờ CLI ghi đè LR lấy từ YAML hoặc checkpoint, và trainer lưu LR đã dùng vào checkpoint mới.

```python
!python collab/train.py -- --max-steps 1 --no-compile --output /content/sana-vton-smoke
```

Dùng `--gradient-checkpointing` hoặc `--no-gradient-checkpointing` sau `--` để bật hoặc tắt gradient checkpointing cho lượt chạy.
Dùng `--compile-scope model` sau `--` để compile toàn bộ denoiser trên CUDA, hoặc `--compile-scope mix-ffn` để compile các khối Mix‑FFN. Dùng `--compile-mode` để chọn mode Inductor, mặc định là `default`. Dùng `--no-compile` để tắt.

Thêm `--max-steps 30 --timing-warmup-steps 10` sau `--` để đo 20 step sau warm-up. Cả 30 step đều train và được ghi vào lịch sử loss.

Dùng `--lora-scope attention` sau `--` cho LoRA self-attention, hoặc `--lora-scope denoiser` cho tất cả các lớp linear và convolution của denoiser. Phạm vi `denoiser` gồm cả convolution 1×1 và depthwise 3×3 của Mix‑FFN, cùng các phép chiếu patch, timestep và output. Depthwise 3×3 dùng rank 1 trên từng kênh. Khi train tiếp từ checkpoint LoRA cũ, trainer nạp các adapter đã lưu và khởi tạo adapter bổ sung với đầu ra bằng 0.

Dùng `--full-attention` sau `--` để cập nhật trực tiếp trọng số self-attention. Trainer gộp các adapter khi khởi tạo từ checkpoint LoRA chỉ ở attention. Sau khi gộp, checkpoint lưu trực tiếp các trọng số self-attention.

Trainer cập nhật `latest.pt`, `loss_history.csv` và `loss.png` trong `output` tại mỗi mốc `save_every` và ở step cuối. Khi bật attention loss, `flow_loss.png` và `attention_loss.png` cũng được cập nhật cùng mốc. Model config CURVTON 1.000 ảnh đặt `save_every: 100`. Đặt `output` trên Drive nếu muốn giữ kết quả sau khi runtime kết thúc. [Lưu và đọc file trên Colab](https://colab.research.google.com/notebooks/io.ipynb)

Để bật validation, upload `val_latent_cache.h5` lên Drive rồi truyền các cờ sau.

```python
!python collab/train.py -- \
  --validate \
  --validate-every 200 \
  --validation-inference-steps 20 \
  --validation-cache /content/drive/MyDrive/sana-vton/data/val_latent_cache.h5
```

Có thể đặt các giá trị tương ứng trong `data.validation_cache`, `train.validate`, `train.validate_every` và `train.validation_inference_steps`. Mỗi mốc dùng cùng noise và timestep để đo Flow MSE và attention localization trên cache riêng có mask. Validation cũng lưu ảnh try-on trong `validation/step_<step>/` và đo MSE giữa latent sinh ra và latent target. Cả hai lượt train có hoặc không có attention loss đều hỗ trợ validation. Checkpoint lưu `validation_history` riêng và trainer xuất `validation_history.csv`. Các plot train hiển thị thêm giá trị validation ở đúng step. Đường total validation dùng hệ số attention của từng mốc, còn plot attention hiển thị loss trước khi nhân hệ số.

Để train tiếp, truyền `--init-from /duong/dan/latest.pt` trước `--`, hoặc đặt `model_config: null` và điền `init_from` trong YAML. Dùng `--max-steps` sau `--` hoặc `train.max_steps` trong YAML để chọn số bước chạy thêm. Trainer lấy cấu hình và lịch sử loss từ checkpoint rồi khởi tạo optimizer mới. Với checkpoint cũ chưa có lịch sử, trainer ghi loss kể từ step train tiếp đầu tiên.

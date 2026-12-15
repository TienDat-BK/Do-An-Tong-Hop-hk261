# SANA 1.0 0.6B cho VTON mask-free

Mô hình dùng SANA 1.0 0.6B. Ba luồng latent đích có nhiễu, ảnh người và ảnh áo dùng chung linear self-attention. Mix-FFN chạy convolution riêng trên từng lưới. Mô hình bỏ cross-attention và text encoder, đồng thời chỉ dự đoán flow cho luồng đích.

Pipeline dùng các thành phần SANA của Diffusers. Chọn [config 1024 px](configs/sana_600m_1024_vton.yaml) cho checkpoint chính thức `Sana_600M_1024px_diffusers`, hoặc [config 512 px](configs/sana_600m_512_vton.yaml) cho `Sana_600M_512px_diffusers`. Config 1024 px dùng flow shift 4.0 theo thiết lập train của NVlabs và 3.0 theo sampler trong bản Diffusers phát hành. Có thể nạp checkpoint NVlabs `.pth` 0.6B cùng độ phân giải bằng `--native-checkpoint`.

Cấu hình mặc định chỉ huấn luyện LoRA trên các phép chiếu Q, K, V và đầu ra của linear self-attention ở cả 28 block. Rank và alpha mặc định là 8. File `latest.pt` lưu adapter và embedding loại luồng cố định để nạp cùng checkpoint gốc khi sinh ảnh. Các checkpoint cũ dùng cấu hình `train_last_blocks` vẫn nạp được.

Trên CUDA, các config tải biến thể checkpoint FP16, dùng FP16 autocast với GradScaler và cập nhật adapter ở FP32. Linear attention vẫn tích lũy ở FP32. `torch.compile` được bật cho Mix-FFN của từng DiT block. Bước đầu gồm thời gian compile. Dùng `--no-compile` để chạy trực tiếp khi muốn kiểm tra một vài bước hoặc khi runtime thiếu compiler.

## Kích thước từng luồng

[Config ảnh dọc](configs/sana_600m_512x1024_vton.yaml) dùng backbone 1024 px với `noisy` và `person` có kích thước 512×1024, còn `garment` là 512×512. Config ghi riêng `height` và `width` cho cả ba luồng trong `image_sizes`. Kích thước `noisy` cũng là kích thước dùng cho ảnh `target`, mask train và ảnh đầu ra. `latest.pt` lưu các kích thước đã dùng, và inference đọc lại trực tiếp từ checkpoint. Checkpoint cũ dùng `height` và `width` chung vẫn đọc được.

Dùng `--noisy-size`, `--person-size` và `--garment-size` theo thứ tự `WIDTHxHEIGHT` để ghi đè khi train mới hoặc train tiếp. Ví dụ `--noisy-size 512x1024 --person-size 512x1024 --garment-size 512x512`.

## Dữ liệu

Chuẩn bị CSV với tiêu đề và các đường dẫn tương đối so với file CSV hoặc đường dẫn tuyệt đối.

```csv
person,garment,target
people/person_01.jpg,garments/top_02.jpg,targets/person_01_top_02.jpg
```

`person` là ảnh người nguồn, `garment` là ảnh áo tham chiếu và `target` là ảnh đích đã mặc áo đó. Cặp ảnh người nguồn và ảnh đích nên tương ứng về bố cục. Nếu ảnh nguồn trùng ảnh đích trong dữ liệu paired, hãy dùng ảnh người riêng và đổi áo tham chiếu khi đánh giá để kiểm tra mô hình có dựa vào ảnh áo hay không.

Loader resize giữ tỷ lệ rồi đệm ảnh về kích thước từng luồng. Để dùng vùng giữa của ảnh gốc 1024×1024, crop `person`, `target` và `edit_mask` theo cùng khung 512×1024 trước khi ghi manifest.

Với bộ CURVTON Easy áo thân trên, có thể chuẩn bị bản ảnh dọc trong một thư mục riêng:

```bash
python -m sana_vton.preprocess_curvton \
  --manifest sana_vton/data/curvton_easy_upper1000/train.csv \
  --config sana_vton/configs/sana_600m_512x1024_vton.yaml \
  --output sana_vton/data/curvton_easy_upper1000_512x1024
```

Script crop giữa ảnh `person` và `target`, resize `garment`, rồi ghi `train.csv` trỏ vào ba thư mục ảnh đã xử lý. Thêm `--limit` và chọn một thư mục đầu ra riêng để kiểm tra vài cặp trước.

Train mã hóa mỗi ảnh một lần bằng DC-AE rồi giữ latent sạch trong RAM. Một worker CPU tạo trước hai batch, lấy noise và timestep mới cho từng phần tử và gửi batch qua pinned memory để chuyển lên GPU với `non_blocking=True`. Khi hết một lượt ảnh, sampler xáo lại tập và lấy tiếp đến đủ batch. Ví dụ `--limit 2 --batch-size 4` lấy hai bộ ảnh gốc và đưa mỗi bộ vào batch hai lần với noise riêng. Dùng `--batch-size` để ghi đè giá trị trong YAML hoặc checkpoint.

### Attention localization loss

Để bật loss, thêm `--attention-loss` vào lệnh train và dùng manifest có cột `edit_mask`.

```csv
person,garment,target,edit_mask
people/person_01.jpg,garments/top_02.jpg,targets/person_01_top_02.jpg,masks/person_01_top_02.png
```

Mask grayscale cần khớp với bố cục của `target`. Màu trắng là vùng cần sửa, màu đen là vùng cần giữ. Script thu mask về lưới latent, dùng `1 - edit_mask` để đặt trọng số phạt cho mỗi query và lấy trung bình trên batch, query, head và block. Đại lượng bị phạt là tổng tỷ lệ attention dành cho nhóm key áo. Loss mặc định chỉ gồm Flow MSE. Khi bật, dùng `--attention-loss-weight` để chỉnh hệ số của hạng phạt, mặc định là `1.0`. Dùng `--no-attention-loss` để tắt nếu tiếp tục từ checkpoint có bật loss. Suy luận vẫn chạy mask-free.

### Cache latent và mask offline

Sau khi crop ảnh, tạo cache HDF5 từ manifest gồm `person`, `garment` và `target`:

```bash
python -m pip install onnxruntime
python -m sana_vton.precompute_cache \
  --config sana_vton/configs/sana_600m_512x1024_vton.yaml \
  --manifest sana_vton/data/curvton_easy_upper1000_512x1024/train.csv \
  --output sana_vton/data/curvton_easy_upper1000_512x1024/latent_cache.h5
```

Cache chứa ba latent sạch đã áp dụng scaling factor của DC-AE, mask mềm trên lưới latent và thứ tự mẫu theo CSV. Dùng `--latent-cache đường/dẫn/latent_cache.h5` trong lệnh train. `--manifest` là tùy chọn khi train từ cache và dùng để đối chiếu hash của CSV. Train đọc cache vào RAM và tạo noise, timestep mới cho mỗi batch. Khi bật `--attention-loss`, các mẫu có mask rỗng chỉ dùng flow loss.

## Chạy từ thư mục gốc repo

Sau khi cài PyTorch cho môi trường của bạn, chạy:

```bash
python -m pip install -r sana_vton/requirements.txt
python -m sana_vton.train --config sana_vton/configs/sana_600m_1024_vton.yaml \
  --manifest /path/to/train.csv --output sana_vton/checkpoints/smoke-lora-1024 \
  --limit 2 --max-steps 1 --no-compile
python -m sana_vton.inference --checkpoint sana_vton/checkpoints/smoke-lora-1024/latest.pt \
  --person /path/to/person.jpg --garment /path/to/garment.jpg \
  --output sana_vton/outputs/tryon.png
```

Một bước train chỉ kiểm tra đường chạy. Dùng một thư mục output riêng cho lượt fine-tune để giữ checkpoint smoke test. Notebook Colab nằm trong [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).

Terminal hiển thị thanh tiến trình với số bước, loss, tốc độ và thời gian còn lại. Thêm `--progress log` để ghi log theo `log_every`, hoặc `--progress bar` để bật thanh tiến trình khi đầu ra được chuyển qua pipe.

Mỗi lần lưu checkpoint theo `save_every` và ở step cuối, script cập nhật `latest.pt`, bảng `loss_history.csv` và các biểu đồ trong thư mục `--output`. Bảng ghi step, tổng loss, Flow MSE, attention loss trước khi nhân trọng số và hệ số attention loss. Hai cột attention để trống ở những step chạy với attention loss tắt. `loss.png` vẽ tổng loss. Khi bật `--attention-loss`, script lưu thêm `flow_loss.png` và `attention_loss.png`. Mỗi biểu đồ ghi loss từng bước và thêm trung bình trượt 20 bước khi đủ dữ liệu.

Khi train tiếp, script đọc lịch sử loss từ `latest.pt` và nối các step mới vào cùng bảng và biểu đồ, kể cả khi đổi thư mục output. Với checkpoint cũ chưa có lịch sử, bảng và biểu đồ bắt đầu tại step train tiếp đầu tiên.

Để train tiếp, dùng `--init-from đường/dẫn/latest.pt` thay cho `--config`. Script lấy config và trọng số từ checkpoint, khởi tạo lại AdamW và GradScaler, rồi chạy thêm số bước truyền vào `--max-steps`. Ví dụ checkpoint ở bước 200 kết hợp với `--max-steps 400` sẽ lưu checkpoint cuối ở bước 600.

Kiểm thử CPU dùng mô hình và DC-AE khởi tạo nhỏ ở máy cục bộ:

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s sana_vton/tests -v
```

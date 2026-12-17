# Nguồn dữ liệu và cách tái tạo hình

Bốn hình trong report/Images được tạo bằng các bước chạy thật của project trên CPU. Dữ liệu là một bộ ba công khai từ CURVTON-205K, nhánh sample_dataset/easy/female, revision cee932fc2ad3c8e5495d5cd32cecfd37d9ff8243.

Mẫu trang phục: fh_000096_e01_fc_014049_huipil.png. Person và target là ảnh synthetic do dataset cung cấp. Đây là mẫu minh họa quy trình, không khẳng định thuộc tập train 1.000 mẫu của nhóm. Ảnh reconstruction được tạo bằng DC-AE pretrained, không phải kết quả virtual try-on của SANA đã fine-tune.

Nguồn: https://huggingface.co/datasets/curvton2/curvton2/tree/cee932fc2ad3c8e5495d5cd32cecfd37d9ff8243/sample_dataset/easy/female

Metadata, hash ảnh gốc, revision model và phiên bản thư viện nằm trong provenance.json; source.json lưu đường dẫn gốc trên Hugging Face.

## Các bước đã chạy

Từ thư mục gốc repo, dùng Python trong .venv. Đặt HF_HOME thành đường dẫn .venv/hf-cache để dùng lại pretrained models đã tải.

    python -m sana_vton.preprocess_curvton --manifest report/figure_assets/manifest.csv --config sana_vton/configs/sana_600m_512x1024_vton.yaml --output report/figure_assets/prepared --workers 1 --limit 1

    python -m testing.dc_ae_reconstruct report/figure_assets/raw/target.png --size 512x1024 --output-dir report/figure_assets/reconstruction --device cpu

    python -m testing.human_parsing_mask report/figure_assets/prepared/garment/garment.png --manifest report/figure_assets/prepared/train.csv --output-dir report/figure_assets/parsing

    python -m testing.compose_report_figures

Lệnh cuối bố trí các ảnh và crop chi tiết thành panel để chèn báo cáo; nếu thiếu các mask trung gian, script chạy lại cùng SCHP-LIP parser.

## Kết quả diagnostic được ghi nhận

- DC-AE: mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers; CPU, float32.
- Input: 512x1024; latent [B,C,H,W]: [1,32,32,16].
- Scaling factor: 0.41407.
- RGB MAE trong [0,1]: 0.011584; PSNR trước lượng tử hóa ảnh: 27.82 dB.
- SCHP-LIP class IDs: 5, 6, 7.
- Diện tích mask: person 23.8%, target 21.7%, union 26.0%.
- Soft mask: [H,W] = [32,16], lưu float32 trong parsing/soft_mask.npy.

Các con số trên thuộc một ảnh diagnostic, không phải kết quả đánh giá trên toàn tập dữ liệu.

## Quyền sử dụng

Dataset card công bố CC BY-NC 4.0 kèm điều khoản phi thương mại bổ sung liên quan đến dữ liệu synthetic. Bộ ba này được dùng cho minh họa học thuật; khi chia sẻ lại cần giữ thông tin nguồn và điều khoản gốc.

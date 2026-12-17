# Báo cáo

Bố cục hiện tại:

1. Giới thiệu (các mục 1.1–1.3).
2. Các công trình liên quan.
3. Cơ sở lý thuyết.
4. Phương pháp đề xuất và hiện thực.
5. Thực nghiệm và thảo luận.
6. Kết luận và hướng phát triển.

Nội dung thực nghiệm và kết luận giữ nguyên. Phần validation đã đối chiếu đến commit cff3bb8. Mục 4.5 và phụ lục mô tả validation tùy chọn cùng config LoRA rank/alpha 16. Colab vẫn mặc định rank 8.

Bản PDF: [bao_cao.pdf](../output/pdf/bao_cao.pdf), 25 trang.

## Biên dịch

Dùng XeLaTeX từ thư mục report:

    xelatex main.tex
    xelatex main.tex

Hoặc dùng Tectonic:

    tectonic main.tex

Trên Overleaf chọn compiler XeLaTeX. Báo cáo dùng Latin Modern theo template mới. Font được nạp qua tên file trong bộ TeX để không phụ thuộc font hệ thống.

Nếu dùng Tectonic đã tải trong môi trường của project, chạy từ thư mục report:

    ../.venv/tools/tectonic/tectonic.exe main.tex

## Template và thông tin bìa

main.tex áp dụng bố cục từ template (2).tex: bìa có đường kẻ tiêu đề, header kèm logo, footer Page x/y và code block nền xám. Nội dung vẫn được nạp từ Intro, Contents và Outro. Logo, sơ đồ và ảnh giữ trong Images.

Thông tin bìa nằm ở đầu main.tex: CourseName, ReportType, ReportTitle, InstructorName và StudentOneName/StudentOneID, StudentTwoName/StudentTwoID. GVHD: Nguyễn Đức Dũng. Thành viên theo thứ tự: Nguyễn Quang Tiến Đạt — 2410697 và Nguyễn Ngọc Thạch — 2413218.

Các cờ showfigurelist và showtablelist đang bật. showmemberlist đang tắt. Nếu bật, bảng hiển thị hai thành viên theo cùng thứ tự trên bìa. Mục lục giữ hai cấp để gọn như bản trước.

Hình và bảng được giới hạn trong đúng section, subsection hoặc subsubsection bằng placeins và các hook trong main.tex. Chúng có thể chuyển sang trang kế tiếp khi thiếu chỗ, nhưng được đặt trước tiêu đề mục kế tiếp để không chen sang nội dung khác.

## Hình minh họa

Bản in dùng các sơ đồ vector và bốn ảnh pipeline trong Images:

| File | Nội dung |
|---|---|
| triplet_example.png | Bộ ba CURVTON Easy công khai |
| preprocess_example.png | Center crop và resize bằng script của project |
| parsing_example.png | SCHP-LIP masks, union overlay và soft mask 16x32 |
| dcae_reconstruction.png | DC-AE reconstruction và crop chi tiết |

Nguồn là một mẫu synthetic do CURVTON-205K công bố. Target là ảnh của dataset. Các ảnh được dùng để minh họa dữ liệu và quy trình, không đại diện kết quả SANA fine-tune.

Ảnh gốc, các output trung gian, lệnh tái tạo và thông tin nguồn nằm trong [figure_assets](figure_assets/README.md). [provenance.json](figure_assets/provenance.json) lưu revision dataset/model, hash ảnh và phiên bản thư viện.

Môi trường CPU đã được cài trong .venv, pretrained models được cache ở .venv/hf-cache. Để ghép lại các panel từ output có sẵn, chạy từ thư mục gốc:

    .venv/Scripts/python.exe -m testing.compose_report_figures

Kiểm tra thông tin bìa và xác nhận lời cảm ơn, lời cam đoan trước khi nộp. Các file mẫu không được main.tex nạp sẽ không xuất hiện trong PDF.

## Cập nhật theo phản hồi

Phần giới thiệu tập trung vào thời gian inference và chi phí triển khai cho cửa hàng nhỏ và vừa. Phạm vi chỉ xét mask-free virtual try-on. Ý tưởng cache giữa các lượt thử chưa được triển khai và được phân biệt với cache latent phục vụ train.

Phần công trình liên quan bổ sung kiến trúc, tổ chức input và chiến lược chỉ fine-tune self-attention của CatVTON. Hình tổng quan được trích từ paper. Ví dụ biến đổi ngoài vùng thay áo lấy từ CatVTON_testing/test CatVTON.docx. Thời gian khoảng 27 giây cho 25 denoising step trên RTX 4060 Laptop là ghi nhận do nhóm cung cấp, không phải benchmark trong paper.

Mục SANA trình bày pipeline text-to-image gốc và hình benchmark ở 1024x1024 trên A100. Số liệu công bố được tách khỏi kết quả virtual try-on của nhóm. Phần 4.3 mô tả ba learnable role vector sau patch embedding, đối chiếu sana_vton/model.py, runtime.py và các config CURVTON tại commit 8fd600d.

Các hình bổ sung nằm trong Images/paper_figures. Nguồn và crop rectangle được lưu trong figure_assets/provenance.json. Cấu trúc Intro, Contents, Outro và Images giữ nguyên.

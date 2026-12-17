# Báo cáo

Bố cục hiện tại:

1. Giới thiệu (các mục 1.1–1.3).
2. Các công trình liên quan.
3. Cơ sở lý thuyết.
4. Phương pháp đề xuất và hiện thực.
5. Thực nghiệm và thảo luận.
6. Kết luận và hướng phát triển.

Nội dung thực nghiệm và kết luận giữ nguyên. Code đã đối chiếu đến commit cff3bb8; mục 4.5 và phụ lục mô tả validation tùy chọn cùng config LoRA rank/alpha 16. Colab vẫn mặc định rank 8.

Bản PDF: [bao_cao.pdf](../output/pdf/bao_cao.pdf), 22 trang.

## Biên dịch

Dùng XeLaTeX từ thư mục report:

    xelatex main.tex
    xelatex main.tex

Hoặc dùng Tectonic:

    tectonic main.tex

Trên Overleaf chọn compiler XeLaTeX. Báo cáo dùng Latin Modern theo template mới; font được nạp qua tên file trong bộ TeX để không phụ thuộc font hệ thống.

Nếu dùng Tectonic đã tải trong môi trường của project, chạy từ thư mục report:

    ../.venv/tools/tectonic/tectonic.exe main.tex

## Template và thông tin bìa

main.tex áp dụng bố cục từ template (2).tex: bìa có đường kẻ tiêu đề, header kèm logo, footer Page x/y và code block nền xám. Nội dung vẫn được nạp từ Intro, Contents và Outro; logo, sơ đồ và ảnh giữ trong Images.

Thông tin bìa nằm ở đầu main.tex: CourseName, ReportType, ReportTitle, InstructorName và StudentOneName/StudentOneID, StudentTwoName/StudentTwoID. GVHD: Nguyễn Đức Dũng. Thành viên theo thứ tự: Nguyễn Quang Tiến Đạt — 2410697; Nguyễn Ngọc Thạch — 2413218.

Các cờ showfigurelist và showtablelist đang bật. showmemberlist đang tắt; nếu bật, bảng hiển thị hai thành viên theo cùng thứ tự trên bìa. Mục lục giữ hai cấp để gọn như bản trước.

## Hình minh họa

Bản in dùng 8 sơ đồ vector và đủ 4 ảnh pipeline trong Images:

| File | Nội dung |
|---|---|
| triplet_example.png | Bộ ba CURVTON Easy công khai |
| preprocess_example.png | Center crop và resize bằng script của project |
| parsing_example.png | SCHP-LIP masks, union overlay và soft mask 16x32 |
| dcae_reconstruction.png | DC-AE reconstruction và crop chi tiết |

Nguồn là một mẫu synthetic do CURVTON-205K công bố; target là ảnh của dataset. Các ảnh được dùng để minh họa dữ liệu và quy trình, không đại diện kết quả SANA fine-tune.

Ảnh gốc, các output trung gian, lệnh tái tạo và thông tin nguồn nằm trong [figure_assets](figure_assets/README.md). [provenance.json](figure_assets/provenance.json) lưu revision dataset/model, hash ảnh và phiên bản thư viện.

Môi trường CPU đã được cài trong .venv, pretrained models được cache ở .venv/hf-cache. Để ghép lại các panel từ output có sẵn, chạy từ thư mục gốc:

    .venv/Scripts/python.exe -m testing.compose_report_figures

Kiểm tra thông tin bìa và xác nhận lời cảm ơn, lời cam đoan trước khi nộp. Các file mẫu không được main.tex nạp sẽ không xuất hiện trong PDF.

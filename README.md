# Chọn chiến lược transfer learning: phân loại 6 lớp rác trên TrashNet (ResNet-50 + Grad-CAM)

Đồ án môn học: phân loại 6 lớp rác (cardboard, glass, metal, paper, plastic, trash) trên TrashNet bằng ResNet-50. Đồ án so sánh 4 cách transfer learning phổ biến với 1 cách không dùng pretrained, theo độ chính xác, lượng dữ liệu cần và chi phí train, rồi rút ra cách chọn phù hợp với từng lượng dữ liệu. Grad-CAM cho thấy mỗi model "nhìn" vào đâu trong ảnh.

| | |
| --- | --- |
| **Môn học** | CS2203.26.1.CH.02 – Xử lý ảnh và thị giác máy tính |
| **Notebook đã chạy trên Colab** | [`notebooks/completed_colab.ipynb`](notebooks/completed_colab.ipynb) (kiểm thử, phân tích, `RESULTS.md`, hình, Grad-CAM, demo) |
| **Kết quả chi tiết** | [`outputs/analysis/RESULTS.md`](outputs/analysis/RESULTS.md) |

**Kết quả chính** (Macro-F1 trên tập test, %, trung bình 3 seed):

| Phương pháp | 10% dữ liệu | 25% | 50% | 100% |
| --- | --- | --- | --- | --- |
| Huấn luyện từ đầu | 61,9 | 69,9 | 76,1 | 83,4 |
| Linear probing (LP) | 76,5 | 82,2 | 84,3 | 86,0 |
| Tinh chỉnh một phần | **79,1** | **85,8** | 89,4 | 92,5 |
| Tinh chỉnh toàn bộ | 77,7 | 85,7 | **89,8** | **93,9** |
| LoRA | 78,0 | 84,6 | 89,1 | 92,8 |

Quy tắc chọn (δ = 0,03): 10% → LP, 25% và 50% → tinh chỉnh một phần, 100% → tinh chỉnh toàn bộ.

## Cấu trúc thư mục

```text
configs/      cấu hình YAML (default.yaml, colab.yaml)
wastecmp/     mã nguồn: dữ liệu, mô hình, huấn luyện, thống kê, Grad-CAM, demo
scripts/      4 bước chạy thí nghiệm + demo
tests/        kiểm thử pytest
notebooks/    colab.ipynb (bản để chạy), completed_colab.ipynb (bản đã chạy, giữ kết quả)
outputs/      kết quả thí nghiệm: splits/, runs/ (58 lượt), runs_lap_lai/, analysis/, demo/examples/
```

Checkpoint `model.pt` của 5 mô hình dùng cho demo (100% dữ liệu, seed 42; khoảng 95 MB mỗi tệp) nằm trong `outputs/runs/*_f100_s42/` của bản nộp bài. Do dung lượng, các tệp này không được đưa lên GitHub (`.gitignore` loại `*.pt`); có thể huấn luyện lại riêng cho demo vào `outputs/runs_demo` (không đụng tới kết quả chính) bằng `python scripts/run_experiments.py --set paths.runs_subdir=runs_demo --fractions 1.0 --seeds 42`.

## Câu hỏi

1. **Có cần transfer learning không?** H1: cả 4 cách transfer learning đều tốt hơn train từ đầu, ở mọi tỉ lệ dữ liệu (cả 16 ô có KTC 95% của Δ nằm trên 0).
2. **Khi nào nó quan trọng nhất?** H2: lợi thế đó lớn hơn khi ít dữ liệu: (TL − Scratch ở 10%) − (TL − Scratch ở 100%) > 0.
3. **Nên chọn cách nào?** Ở mỗi tỉ lệ dữ liệu, chọn cách train nhanh nhất mà Macro-F1 không kém cách cao nhất quá δ = 0,03 (khoảng 11 trong 379 ảnh test). Báo kèm kết quả khi δ = 0,02 và 0,05.
4. **Model nhìn vào đâu?** Lưới Grad-CAM của 5 phương pháp trên cùng ảnh test.

## Năm phương pháp

| Mã | Phương pháp | Khởi tạo | Được train | Tham số train |
| --- | --- | --- | --- | --- |
| `scratch` | **Train từ đầu** (không pretrained) | Ngẫu nhiên | Toàn mạng | 23,5 triệu (100%) |
| `lp` | **Linear probing** | ImageNet | Chỉ đầu FC (hồi quy logistic) | 12 nghìn (0,05%) |
| `partial` | **Partial fine-tuning** | ImageNet | `layer4` + đầu FC | 15,0 triệu (64%) |
| `full` | **Full fine-tuning** | ImageNet | Toàn mạng | 23,5 triệu (100%) |
| `lora` | **LoRA** | ImageNet | Ma trận hạng thấp (r = 8) cộng vào mọi lớp tích chập `layer1`–`layer4` + đầu FC | 0,65 triệu (2,7%) |

- **LoRA** (Hu và cộng sự, 2022) đại diện cho nhóm tinh chỉnh tiết kiệm tham số (PEFT). Nó vốn dùng cho Transformer; ở đây áp lên lớp tích chập theo cách thư viện PEFT làm: W giữ nguyên, cộng thêm (α/r)·B·A, B khởi tạo bằng 0.
- **BatchNorm** chỉ cập nhật thống kê nếu thuộc phần được train.

## Thiết kế thí nghiệm

- **Dữ liệu:** TrashNet (2.527 ảnh), loại ảnh trùng MD5, chia phân tầng 70/15/15 (seed 42). Train dùng 10%, 25%, 50%, 100% tập train. Mỗi seed rút tập con riêng, lồng nhau và phân tầng; mọi phương pháp cùng seed dùng chung tập con. Val và test luôn đầy đủ.
- **Train:**
    - AdamW (weight decay 0,01), cosine, batch 32, label smoothing 0,1, loss cân bằng lớp, augmentation, AMP.
    - Learning rate phổ biến, không dò: 1e-4 cho trọng số ImageNet được mở, 1e-3 cho phần khởi tạo mới (đầu FC, ma trận LoRA, toàn bộ Scratch).
    - Dừng sớm theo Macro-F1 val. Partial FT, Full FT, LoRA: tối đa 50 epoch, kiên nhẫn 10. Scratch: tối đa 200 epoch, kiên nhẫn 30 (rộng hơn, có lợi cho Scratch). Ở tỉ lệ nhỏ, số epoch được nâng để có ít nhất 1.000 bước (Scratch: 4.000).
- **LP** là hồi quy logistic trên feature ImageNet đóng băng, hệ số C chọn trên val. Các cách khác chọn epoch dừng trên val. Cả hai đều là chọn mức regularization trên val, nên không cách nào được dò nhiều hơn hẳn.
- **3 seed** (42, 43, 44). LP tất định nên chạy 1 lần cho mỗi tập con.
- **Chỉ số:** Macro-F1 trên test (lớp `trash` ít ảnh). Báo kèm Accuracy, F1 từng lớp, ma trận nhầm lẫn, thời gian train, số tham số, dung lượng lưu, bộ nhớ GPU.
- **Thống kê:** trung bình ± độ lệch chuẩn qua 3 seed. KTC 95% từ bootstrap phân cấp (lấy mẫu lại seed, rồi ảnh test; cùng ảnh cho mọi phương pháp). KTC không chứa 0 là "khác biệt có ý nghĩa", ngược lại là "chưa kết luận được".

## Thay đổi sau lượt chạy thử (seed 42)

Lượt chạy thử đã được xem, cả val lẫn test, trước khi chốt các điểm dưới đây. Bản chạy cuối là lần chạy mới với 3 seed.

| Thay đổi | Lý do |
| --- | --- |
| Ngân sách Scratch 80 → 200 epoch | Lượt 100% tốt nhất ở epoch 80/80, val vẫn tăng |
| Ngân sách Partial FT, Full FT, LoRA 30 → 50 epoch | Nhiều lượt có epoch tốt nhất sát trần |
| Learning rate trọng số ImageNet 2e-5 → 1e-4 | 2e-5 là mức quen dùng cho Transformer; với CNN, 1e-4 phổ biến hơn. Full FT ở lượt chạy thử học chậm |
| Mỗi seed rút tập con riêng | Ở 10% (khoảng 180 ảnh), kết quả phụ thuộc ảnh rút trúng |
| Quy tắc chọn với δ = 0,03 | Chốt sau khi xem seed 42, nên báo kèm kết quả với δ = 0,02 và 0,05 |

**Thay đổi sau lượt chạy chính:** bỏ quy tắc phụ "thời gian train chênh dưới 10% thì chọn cách ít tham số hơn" (`selection.time_tie` = 0), để quy tắc chọn đúng như báo cáo: chọn cách train nhanh nhất trong các ứng viên. Thay đổi này chỉ đổi khuyến nghị ở 25% dữ liệu (LoRA → Partial FT, vốn vừa nhanh nhất vừa có Macro-F1 cao nhất) và độ nhạy δ = 0,02 ở 10% dữ liệu (Partial FT → Full FT); muốn dùng lại quy tắc cũ thì đặt `--set selection.time_tie=0.1`.

## Chạy trên Google Colab

1. Nếu đã có kết quả chạy thử: đổi tên `MyDrive/waste-tl-compare/outputs` thành `outputs_pilot`.
2. Upload thư mục này lên `MyDrive/waste-tl-compare` (không cần `.git`).
3. Mở `notebooks/colab.ipynb`, chọn **Runtime → Change runtime type → T4 GPU**, chạy lần lượt các ô. Bản đã chạy, giữ nguyên kết quả, là `notebooks/completed_colab.ipynb`.

| Phiên | Nội dung | Thời gian ước tính trên T4 |
| --- | --- | --- |
| 1 | Cài đặt, kiểm thử, dữ liệu, seed 42 | ~1 giờ 45 |
| 2 | Seed 43 | ~1 giờ 40 |
| 3 | Seed 44, Grad-CAM, phân tích | ~1 giờ 45 |

Mỗi seed tốn khoảng 1 giờ cho Scratch và khoảng 35 phút cho Partial FT, Full FT, LoRA cộng lại. Phiên bị ngắt thì chạy lại 3 ô đầu và ô đang dở: các lượt đã xong được bỏ qua.

## Chạy trên máy có GPU

```bash
pip install -r requirements.txt
python -m pytest -q -m "not slow"     # kiểm thử nhanh
python scripts/prepare_data.py        # 1. tải dữ liệu, chia tập
python scripts/run_experiments.py     # 2. train mọi (phương pháp, tỉ lệ, seed); thêm --methods/--fractions/--seeds để chạy một phần
python scripts/make_gradcam.py        # 3. Grad-CAM
python scripts/analyze.py             # 4. thống kê, hình, RESULTS.md
```

## Demo Gradio

Tải một ảnh lên (hoặc chụp bằng webcam, hoặc chọn ảnh ví dụ) để xem dự đoán top-3 và bản đồ Grad-CAM của cả 5 phương pháp cạnh nhau; có thể chọn lớp cần giải thích để so sánh vùng chú ý của các mô hình cho cùng một lớp.

- Demo dùng các checkpoint `model.pt` (100% dữ liệu, seed 42), tìm lần lượt trong `outputs/runs` rồi `outputs/runs_demo`. Phương pháp nào thiếu checkpoint thì được bỏ qua và ghi chú trên giao diện.
- Lần chạy đầu chép vài ảnh của tập test vào `outputs/demo/examples/` (cần dữ liệu TrashNet; các lần sau không cần).
- Trên Colab: mục 7 trong notebook, tạo link công khai `*.gradio.live` (tồn tại khoảng 72 giờ, tắt khi phiên dừng).
- Độ tin cậy hiển thị đã được hiệu chỉnh bằng nhiệt độ T học trên tập kiểm định (temperature scaling): ba cách tinh chỉnh dùng làm mượt nhãn nên xác suất gốc thấp hơn thực tế, còn LP thì không, nên độ tin cậy gốc không so sánh được giữa các phương pháp. Phép hiệu chỉnh không đổi lớp dự đoán và bản đồ Grad-CAM. Trong giao diện hiện tại, phép hiệu chỉnh luôn bật (ô bật/tắt đang được ẩn, có thể bật lại trong `wastecmp/demo.py`).
- Ảnh được đưa về 224×224 bằng cách cắt vùng giữa như khi đánh giá. Mã nguồn có thêm cách thứ hai: giữ gần như toàn bộ ảnh (cắt bớt phần vượt tỉ lệ 4:3 rồi co về hình vuông) cho ảnh có vật nằm sát mép (tham số `full` của `DemoPredictor.predict`); ô chọn này đang được ẩn trên giao diện, có thể bật lại trong `wastecmp/demo.py`.
- Hai cột chi phí: **Suy luận** là thời gian dự đoán một ảnh trên máy đang chạy demo (trung vị 3 lần, không gồm Grad-CAM). Trước khi mở giao diện, mỗi mô hình được chạy khởi động để lần bấm đầu không bị cộng chi phí khởi tạo GPU; LoRA được cộng gộp (α/r)·B·A vào trọng số gốc khi nạp (`merge_lora`, dự đoán không đổi), nên năm mô hình cùng kiến trúc và suy luận xấp xỉ nhau. **Huấn luyện** là thời gian mỗi lượt với 100% dữ liệu, trung bình các seed trong `outputs/runs` (đọc từ `result.json`, đo trên T4 khi làm thí nghiệm), trùng với bảng chi phí trong báo cáo.

```bash
pip install "gradio>=5,<6"
python scripts/demo.py                                   # trên máy: mở http://127.0.0.1:7860
python scripts/demo.py --config configs/colab.yaml --share   # trên Colab
```

Nếu thiếu checkpoint của phương pháp nào (ví dụ bị ghi đè khi upload lại thư mục), có thể huấn luyện lại riêng cho demo vào `outputs/runs_demo` mà không đụng tới kết quả chính (thay `scratch` bằng phương pháp còn thiếu):

```bash
python scripts/run_experiments.py --set paths.runs_subdir=runs_demo --methods scratch --fractions 1.0 --seeds 42
```

## Đầu ra (`outputs/`)

| Thư mục / file | Nội dung |
| --- | --- |
| `splits/` | Chia tập và thứ hạng để rút tập con |
| `runs/<phương pháp>_f<phần trăm>_s<seed>/` | Chỉ số, thời gian, Macro-F1 val theo epoch, dự đoán val/test; `model.pt` ở 100% dữ liệu, seed 42 |
| `analysis/RESULTS.md` | Kiểm tra tính đúng, bảng, giả thuyết, so sánh, quy tắc chọn, kết luận |
| `analysis/figures/` | Hình 1–7: đường cong dữ liệu, cột 100%, quy tắc chọn, học theo epoch, so với Scratch, so 4 cách, F1 từng lớp và ma trận nhầm lẫn |
| `analysis/gradcam/` | Lưới Grad-CAM + CSV để đếm tay heatmap `tren_vat` / `ngoai_vat` |
| `demo/examples/`, `runs_demo/` | Ảnh ví dụ của demo Gradio; checkpoint huấn luyện lại riêng cho demo (nếu có) |
| `runs_lap_lai/` | 10 lượt huấn luyện lại ở 100% dữ liệu với đúng cấu hình và seed (LP: seed 42; Partial FT, Full FT, LoRA: seed 42–44). Dự đoán val/test trùng khớp từng ảnh với lượt tương ứng trong `runs/`: bằng chứng kết quả tái lập được |

## Hạn chế

- Một bộ dữ liệu (ảnh nền trắng, một vật mỗi ảnh) và một kiến trúc (ResNet-50).
- Learning rate không dò. Thứ hạng giữa các cách rất sát nhau (như Full FT và LoRA) có thể đổi theo learning rate.
- Tập test 379 ảnh: chênh lệch dưới khoảng 0,04 Macro-F1 khó phân biệt.
- LoRA được thiết kế cho Transformer; kết quả trên CNN ở đây không nói thay cho Transformer.

## Tài liệu tham khảo

- He, K. và cộng sự (2016). Deep Residual Learning for Image Recognition. CVPR.
- Hu, E. J. và cộng sự (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR.
- Kumar, A. và cộng sự (2022). [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054). ICLR.
- He, K., Girshick, R., Dollár, P. (2019). [Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883). ICCV.
- Raghu, M. và cộng sự (2019). [Transfusion: Understanding Transfer Learning for Medical Imaging](https://arxiv.org/abs/1902.07208). NeurIPS.
- Biderman, D. và cộng sự (2024). [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673). arXiv:2405.09673.
- Selvaraju, R. R. và cộng sự (2017). Grad-CAM. ICCV.
- Yang, M., Thung, G. (2016). Classification of Trash for Recyclability Status. CS229, Stanford.

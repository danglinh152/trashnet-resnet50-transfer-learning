# Kết quả: so sánh các chiến lược transfer learning – phân loại 6 lớp rác trên TrashNet (ResNet-50)

- **Dữ liệu:** TrashNet, train/val/test = 1766/379/379 ảnh; train dùng 10% (180 ảnh), 25% (443 ảnh), 50% (884 ảnh), 100% (1766 ảnh); mỗi seed rút tập con riêng, lồng nhau và phân tầng; mọi phương pháp cùng seed dùng chung tập con.
- **Phương pháp:** Train từ đầu, Linear probing, Partial FT (layer4), Full fine-tuning, LoRA. 3 seed; LP tất định nên chạy 1 lần cho mỗi tập con.
- **Train:** learning rate phổ biến, không dò: 1e-4 cho trọng số ImageNet được mở, 1e-3 cho phần khởi tạo mới. Giữ epoch có Macro-F1 val cao nhất; LP chọn hệ số C trên val. Tập test chỉ dùng để báo kết quả.
- **Thống kê:** trung bình ± độ lệch chuẩn qua các seed; KTC 95% từ bootstrap phân cấp (5000 lần: lấy mẫu lại seed, rồi ảnh test). KTC không chứa 0 thì "khác biệt có ý nghĩa", ngược lại "chưa kết luận được".
- **Quy tắc chọn:** ở mỗi tỉ lệ dữ liệu, chọn cách train nhanh nhất mà Macro-F1 không kém cách cao nhất quá δ = 0.03.

## Kiểm tra tính đúng

| Kiểm tra | Kết quả | Chi tiết |
| --- | --- | --- |
| Không còn ảnh trùng hoàn toàn (MD5) trong TrashNet | ĐẠT | đã loại 3 ảnh; train/val/test = {'train': 1766, 'val': 379, 'test': 379} |
| Ảnh test có ảnh gần trùng trong train (pHash ≤ 6; chỉ báo, không loại) | LƯU Ý | 9 ảnh |
| Tập con theo tỉ lệ lồng nhau và đủ 6 lớp, ở mọi seed | ĐẠT | 10%: 180 ảnh, 25%: 443 ảnh, 50%: 884 ảnh, 100%: 1766 ảnh |
| Mọi phương pháp dùng đúng cùng tập con train ở mỗi (tỉ lệ, seed) | ĐẠT | 12 cặp (tỉ lệ, seed) |
| Mọi lượt chấm trên đúng cùng tập val và test | ĐẠT | val: 1 phiên bản, test: 1 phiên bản |
| Hồi quy logistic (LP) hội tụ | ĐẠT | 10/10 lượt |
| Phần bị đóng băng không đổi (tham số, và thống kê BN của phần không train) | ĐẠT | max Δ = 0.0e+00 |
| Mọi lượt dùng đúng ngân sách epoch, tập con và learning rate của config hiện tại | ĐẠT | đúng |
| Lượt chạy hết trần epoch với epoch tốt nhất trong 20% epoch cuối (có thể cần ngân sách dài hơn) | LƯU Ý | scratch_f050_s43, scratch_f100_s43 |
| Mọi lượt chạy trên cùng loại thiết bị (thời gian train so sánh được) | ĐẠT | Tesla T4 |
| Đủ mọi lượt đã lên kế hoạch | ĐẠT | 58 lượt |

Có dòng KHÔNG ĐẠT thì sửa và chạy lại trước khi diễn giải.

## 1. Kết quả chính (100% dữ liệu train)

**Bảng 1**

| Phương pháp | Tham số train | % tham số | Seed | Macro-F1 test | Accuracy test | Macro-F1 val | Epoch tốt nhất / đã chạy | Train acc lúc tốt nhất |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train từ đầu | 23.520.326 | 100.00 | 3 | 0.834 ± 0.015 | 0.850 ± 0.016 | 0.856 ± 0.017 | 159/189, 183/200, 99/129 | 0.964 ± 0.035 |
| Linear probing | 12.294 | 0.05 | 1 | 0.860 | 0.879 | 0.880 | — | — |
| Partial FT (layer4) | 14.977.030 | 63.68 | 3 | 0.925 ± 0.018 | 0.938 ± 0.012 | 0.928 ± 0.005 | 38/48, 11/21, 25/35 | 1.000 ± 0.001 |
| Full fine-tuning | 23.520.326 | 100.00 | 3 | 0.939 ± 0.004 | 0.944 ± 0.003 | 0.948 ± 0.012 | 17/27, 8/18, 19/29 | 0.999 ± 0.001 |
| LoRA | 646.150 | 2.68 | 3 | 0.928 ± 0.008 | 0.940 ± 0.004 | 0.942 ± 0.011 | 13/23, 20/30, 15/25 | 0.998 ± 0.001 |

Hình 2: `figures/h2_bars_full.png` · Hình 4 (học theo epoch): `figures/h4_learning_curves.png`

**F1 từng lớp trên test**

| Phương pháp | cardboard | glass | metal | paper | plastic | trash |
| --- | --- | --- | --- | --- | --- | --- |
| Train từ đầu | 0.950 ± 0.018 | 0.832 ± 0.030 | 0.785 ± 0.011 | 0.897 ± 0.018 | 0.820 ± 0.030 | 0.719 ± 0.052 |
| Linear probing | 0.926 | 0.861 | 0.878 | 0.928 | 0.833 | 0.737 |
| Partial FT (layer4) | 0.975 ± 0.006 | 0.954 ± 0.009 | 0.922 ± 0.013 | 0.948 ± 0.007 | 0.916 ± 0.016 | 0.837 ± 0.062 |
| Full fine-tuning | 0.984 ± 0.007 | 0.950 ± 0.007 | 0.918 ± 0.009 | 0.968 ± 0.012 | 0.904 ± 0.006 | 0.908 ± 0.011 |
| LoRA | 0.978 ± 0.004 | 0.949 ± 0.008 | 0.936 ± 0.012 | 0.961 ± 0.005 | 0.900 ± 0.007 | 0.843 ± 0.032 |

Hình 7a: `figures/h7a_per_class.png` · Hình 7b: `figures/h7b_confusion.png`

## 2. Có cần transfer learning không?

**Bảng 2 – Giả thuyết**

| Mã | Phát biểu | Phép đo | Ước lượng | Kết luận |
| --- | --- | --- | --- | --- |
| H1 | Cả 4 cách transfer learning đều tốt hơn train từ đầu, ở mọi tỉ lệ dữ liệu | Δ Macro-F1 test (phương pháp − Scratch), từng ô | 15/16 ô có cận dưới KTC > 0; ô yếu nhất: LP − Scratch ở 100%: +0.027 [-0.024; +0.076] | **ủng hộ một phần** |
| H2 | Lợi thế của transfer learning so với train từ đầu lớn hơn khi ít dữ liệu (10% so với 100%) | (TL − Scratch ở 10%) − (TL − Scratch ở 100%), TL = trung bình 4 cách | +0.080 [+0.023; +0.137] | **ủng hộ** |

H1 được ủng hộ khi cả 16 ô có KTC nằm trên 0.

**Từng phương pháp − train từ đầu**

| Tỉ lệ dữ liệu | So sánh | Δ Macro-F1 | KTC 95% | Kết luận |
| --- | --- | --- | --- | --- |
| 10% | LP − Scratch | +0.146 | [+0.077; +0.214] | khác biệt có ý nghĩa |
| 10% | Partial FT − Scratch | +0.172 | [+0.114; +0.229] | khác biệt có ý nghĩa |
| 10% | Full FT − Scratch | +0.159 | [+0.108; +0.210] | khác biệt có ý nghĩa |
| 10% | LoRA − Scratch | +0.162 | [+0.101; +0.219] | khác biệt có ý nghĩa |
| 25% | LP − Scratch | +0.123 | [+0.064; +0.181] | khác biệt có ý nghĩa |
| 25% | Partial FT − Scratch | +0.159 | [+0.088; +0.230] | khác biệt có ý nghĩa |
| 25% | Full FT − Scratch | +0.158 | [+0.099; +0.219] | khác biệt có ý nghĩa |
| 25% | LoRA − Scratch | +0.147 | [+0.103; +0.193] | khác biệt có ý nghĩa |
| 50% | LP − Scratch | +0.082 | [+0.021; +0.139] | khác biệt có ý nghĩa |
| 50% | Partial FT − Scratch | +0.133 | [+0.074; +0.190] | khác biệt có ý nghĩa |
| 50% | Full FT − Scratch | +0.137 | [+0.070; +0.199] | khác biệt có ý nghĩa |
| 50% | LoRA − Scratch | +0.130 | [+0.067; +0.192] | khác biệt có ý nghĩa |
| 100% | LP − Scratch | +0.027 | [-0.024; +0.076] | chưa kết luận được |
| 100% | Partial FT − Scratch | +0.092 | [+0.045; +0.142] | khác biệt có ý nghĩa |
| 100% | Full FT − Scratch | +0.105 | [+0.069; +0.147] | khác biệt có ý nghĩa |
| 100% | LoRA − Scratch | +0.094 | [+0.056; +0.135] | khác biệt có ý nghĩa |

Hình 5: `figures/h5_tl_vs_scratch.png`

## 3. Theo lượng dữ liệu train

**Bảng 3 – Macro-F1 test** (trung bình ± độ lệch chuẩn qua các seed)

| Phương pháp | 10% (180 ảnh) | 25% (443 ảnh) | 50% (884 ảnh) | 100% (1766 ảnh) |
| --- | --- | --- | --- | --- |
| Train từ đầu | 0.619 ± 0.012 | 0.699 ± 0.031 | 0.761 ± 0.028 | 0.834 ± 0.015 |
| Linear probing | 0.765 ± 0.027 | 0.822 ± 0.006 | 0.843 ± 0.012 | 0.860 |
| Partial FT (layer4) | 0.791 ± 0.012 | 0.858 ± 0.017 | 0.894 ± 0.008 | 0.925 ± 0.018 |
| Full fine-tuning | 0.777 ± 0.004 | 0.857 ± 0.019 | 0.898 ± 0.016 | 0.939 ± 0.004 |
| LoRA | 0.780 ± 0.022 | 0.846 ± 0.021 | 0.891 ± 0.012 | 0.928 ± 0.008 |

Hình 1: `figures/h1_data_efficiency.png`

## 4. So sánh 4 cách transfer learning

| Tỉ lệ dữ liệu | So sánh | Δ Macro-F1 | KTC 95% | Kết luận |
| --- | --- | --- | --- | --- |
| 10% | LP − Partial FT | -0.025 | [-0.071; +0.014] | chưa kết luận được |
| 10% | LP − Full FT | -0.012 | [-0.066; +0.036] | chưa kết luận được |
| 10% | LP − LoRA | -0.015 | [-0.054; +0.025] | chưa kết luận được |
| 10% | Partial FT − Full FT | +0.013 | [-0.022; +0.047] | chưa kết luận được |
| 10% | Partial FT − LoRA | +0.010 | [-0.024; +0.047] | chưa kết luận được |
| 10% | Full FT − LoRA | -0.003 | [-0.046; +0.041] | chưa kết luận được |
| 25% | LP − Partial FT | -0.036 | [-0.079; +0.004] | chưa kết luận được |
| 25% | LP − Full FT | -0.035 | [-0.083; +0.010] | chưa kết luận được |
| 25% | LP − LoRA | -0.024 | [-0.069; +0.018] | chưa kết luận được |
| 25% | Partial FT − Full FT | +0.001 | [-0.041; +0.041] | chưa kết luận được |
| 25% | Partial FT − LoRA | +0.012 | [-0.043; +0.063] | chưa kết luận được |
| 25% | Full FT − LoRA | +0.011 | [-0.028; +0.054] | chưa kết luận được |
| 50% | LP − Partial FT | -0.051 | [-0.091; -0.014] | khác biệt có ý nghĩa |
| 50% | LP − Full FT | -0.055 | [-0.096; -0.016] | khác biệt có ý nghĩa |
| 50% | LP − LoRA | -0.048 | [-0.084; -0.015] | khác biệt có ý nghĩa |
| 50% | Partial FT − Full FT | -0.004 | [-0.043; +0.035] | chưa kết luận được |
| 50% | Partial FT − LoRA | +0.003 | [-0.037; +0.038] | chưa kết luận được |
| 50% | Full FT − LoRA | +0.007 | [-0.028; +0.040] | chưa kết luận được |
| 100% | LP − Partial FT | -0.065 | [-0.105; -0.025] | khác biệt có ý nghĩa |
| 100% | LP − Full FT | -0.078 | [-0.116; -0.045] | khác biệt có ý nghĩa |
| 100% | LP − LoRA | -0.067 | [-0.107; -0.032] | khác biệt có ý nghĩa |
| 100% | Partial FT − Full FT | -0.013 | [-0.047; +0.016] | chưa kết luận được |
| 100% | Partial FT − LoRA | -0.003 | [-0.035; +0.028] | chưa kết luận được |
| 100% | Full FT − LoRA | +0.011 | [-0.010; +0.035] | chưa kết luận được |

Hình 6: `figures/h6_tl_pairs.png`

Với 379 ảnh test, hai cách chênh nhau dưới khoảng 0,04 thường "chưa kết luận được": viết "không phát hiện khác biệt", không viết "bằng nhau". Khi đó lựa chọn dựa vào chi phí (mục 5, 7).

## 5. Chi phí

**Bảng 4** (dung lượng riêng = phần tham số được train, float32: thứ phải lưu thêm cho mỗi bài toán mới. Thời gian gồm cả chấm val mỗi epoch; LP gồm trích feature và chọn C. Bộ nhớ GPU đo trong các bước train, cùng batch. Chi phí suy luận như nhau: cả 5 cách đều là một ResNet-50, nhánh LoRA gộp được vào trọng số.)

| Phương pháp | Tham số train | Dung lượng riêng mỗi bài toán (MB) | Phút / lượt, 10% | Phút / lượt, 25% | Phút / lượt, 50% | Phút / lượt, 100% | Bộ nhớ GPU đỉnh (MB), 100% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train từ đầu | 23.520.326 | 94.08 | 11.6 ± 1.7 | 12.1 ± 1.8 | 15.1 ± 1.6 | 27.9 ± 5.1 | 1796 ± 0 |
| Linear probing | 12.294 | 0.05 | 0.1 ± 0.0 | 0.1 ± 0.0 | 0.2 ± 0.0 | 0.3 | 427 |
| Partial FT (layer4) | 14.977.030 | 59.91 | 2.5 ± 0.1 | 2.0 ± 0.1 | 1.9 ± 0.7 | 4.9 ± 1.5 | 473 ± 0 |
| Full fine-tuning | 23.520.326 | 94.08 | 2.4 ± 0.4 | 2.2 ± 0.7 | 2.0 ± 0.7 | 4.1 ± 0.8 | 1797 ± 0 |
| LoRA | 646.150 | 2.58 | 3.0 ± 0.5 | 2.0 ± 0.3 | 2.5 ± 0.7 | 4.7 ± 0.5 | 1399 ± 0 |

## 6. Grad-CAM

Model 100% dữ liệu, seed 42; mỗi lưới: một hàng một ảnh, một cột một phương pháp. Ảnh chọn theo quy tắc với seed cố định. Đếm tay bằng CSV đi kèm (cột `vung_chu_y_*`: `tren_vat` / `ngoai_vat`) rồi báo "M trên N ảnh heatmap nằm trên vật" cho từng phương pháp. Grad-CAM cho biết model dựa vào vùng nào, không chứng minh quan hệ nhân quả.

- `gradcam/ngau_nhien.png`
- `gradcam/scratch_sai_tl_dung.png`
- `gradcam/tl_bat_dong.png`
- `gradcam/tat_ca_sai.png`

## 7. Chiến lược lựa chọn

**Bảng 5 – Quy tắc chọn theo lượng dữ liệu** (δ = 0.03)

| Dữ liệu train | Cao nhất | Ứng viên (≥ cao nhất − 0.03) | Khuyến nghị | Δ so với cao nhất [KTC 95%] | Nếu δ = 0.02 | Nếu δ = 0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| 10% (180 ảnh) | Partial FT (0.791; 2.5 phút) | Partial FT (0.791), LoRA (0.780), Full FT (0.777), LP (0.765) | **LP** (0.765; 0.1 phút) | -0.025 [-0.071; +0.014] | Full FT | LP |
| 25% (443 ảnh) | Partial FT (0.858; 2.0 phút) | Partial FT (0.858), Full FT (0.857), LoRA (0.846) | **Partial FT** (0.858; 2.0 phút) | — | Partial FT | LP |
| 50% (884 ảnh) | Full FT (0.898; 2.0 phút) | Full FT (0.898), Partial FT (0.894), LoRA (0.891) | **Partial FT** (0.894; 1.9 phút) | -0.004 [-0.043; +0.035] | Partial FT | Partial FT |
| 100% (1766 ảnh) | Full FT (0.939; 4.1 phút) | Full FT (0.939), LoRA (0.928), Partial FT (0.925) | **Full FT** (0.939; 4.1 phút) | — | Full FT | Full FT |

Hình 3: `figures/h3_selection.png`

**Bảng 6 – Theo ràng buộc thực tế** (đọc từ các cột đo được, không phải từ quy tắc)

| Tình huống | Câu hỏi | Theo số liệu đồ án |
| --- | --- | --- |
| Cần train nhanh nhất, ít GPU | Cách nào train nhanh nhất mà vẫn dùng được? | LP: 0.3 phút/lượt, Macro-F1 0.860 (100% dữ liệu) |
| Nhiều bài toán, phải lưu nhiều model | Cách nào lưu ít nhất cho mỗi bài toán? | LP: 0.05 MB, Macro-F1 0.860; LoRA: 2.58 MB, Macro-F1 0.928 |
| Cần độ chính xác cao nhất | Cách đứng đầu có hơn rõ rệt cách thứ hai không? | Full FT (0.939); so với LoRA: +0.011 [-0.010; +0.035], chưa kết luận được |
| Có nên train từ đầu không? | Khoảng cách bao nhiêu, có thu hẹp từ 10% đến 100% không? | H1: ủng hộ một phần; H2: ủng hộ (+0.080 [+0.023; +0.137]) |

## 8. Kết luận

### Phần A – Từ thực nghiệm (ResNet-50, TrashNet, công thức train này)

- **H1 – Cả 4 cách transfer learning đều tốt hơn train từ đầu, ở mọi tỉ lệ dữ liệu: ủng hộ một phần.** 15/16 ô có cận dưới KTC > 0; ô yếu nhất: LP − Scratch ở 100%: +0.027 [-0.024; +0.076].
- **H2 – Lợi thế của transfer learning so với train từ đầu lớn hơn khi ít dữ liệu (10% so với 100%): ủng hộ.** +0.080 [+0.023; +0.137].
- **10% dữ liệu (180 ảnh train):** theo quy tắc chọn (δ = 0.03), nên chọn **LP** (0.765; 0.1 phút/lượt) thay cho cách cao nhất Partial FT (0.791; 2.5 phút/lượt): train nhanh hơn. Chênh lệch -0.025 [-0.071; +0.014].
- **25% dữ liệu (443 ảnh train):** theo quy tắc chọn (δ = 0.03), nên chọn **Partial FT**: Macro-F1 cao nhất (0.858) và không có cách nào rẻ hơn mà kém không quá δ.
- **50% dữ liệu (884 ảnh train):** theo quy tắc chọn (δ = 0.03), nên chọn **Partial FT** (0.894; 1.9 phút/lượt) thay cho cách cao nhất Full FT (0.898; 2.0 phút/lượt): train nhanh hơn. Chênh lệch -0.004 [-0.043; +0.035].
- **100% dữ liệu (1766 ảnh train):** theo quy tắc chọn (δ = 0.03), nên chọn **Full FT**: Macro-F1 cao nhất (0.939) và không có cách nào rẻ hơn mà kém không quá δ.
- **Khuyến nghị theo δ** (δ = 0.02 / 0.03 / 0.05): 10%: Full FT / LP / LP; 25%: Partial FT / Partial FT / LP; 50%: Partial FT / Partial FT / Partial FT; 100%: Full FT / Full FT / Full FT.

### Phần B – Bối cảnh từ tài liệu (đồ án không kiểm chứng các tình huống này)

| Tình huống | Xu hướng trong tài liệu | Nguồn | Bối cảnh của nguồn |
| --- | --- | --- | --- |
| Dữ liệu test lệch phân phối so với dữ liệu train | Full FT cao hơn LP trong phân phối nhưng có thể kém hơn ngoài phân phối | [Kumar và cộng sự, 2022](https://arxiv.org/abs/2202.10054) | Nhiều bộ dữ liệu có dịch chuyển phân phối |
| Nhiều dữ liệu, train đủ lâu | Train từ đầu đuổi kịp model pretrained; pretraining chủ yếu giúp hội tụ nhanh hơn | [He và cộng sự, 2019](https://arxiv.org/abs/1811.08883) | Phát hiện vật thể trên COCO |
| Domain rất khác ImageNet | Lợi ích từ ImageNet nhỏ; model nhỏ train từ đầu cạnh tranh được | [Raghu và cộng sự, 2019](https://arxiv.org/abs/1902.07208) | Ảnh y tế |
| LoRA khi nhiều dữ liệu hoặc nhiệm vụ khó | LoRA kém Full FT, nhưng quên kiến thức cũ ít hơn | [Biderman và cộng sự, 2024](https://arxiv.org/abs/2405.09673) | Mô hình ngôn ngữ lớn, không phải CNN |

## Cách phát biểu

| Bằng chứng | Được viết | Không viết |
| --- | --- | --- |
| KTC của hiệu số không chứa 0 | "X tốt hơn Y [Δ, KTC] trong thí nghiệm này" | "chứng minh", "luôn luôn" |
| KTC chứa 0 | "không phát hiện khác biệt", "chưa kết luận được" | "hòa nhau", "bằng nhau" |
| Khuyến nghị theo quy tắc | "theo quy tắc chọn (δ = 0.03), nên chọn …" | "… là phương pháp tốt nhất" |

- Kết luận gắn với phạm vi: TrashNet, ResNet-50, 3 seed, learning rate cố định (không dò).
- Train acc đo trên ảnh train đã augment, nên thấp hơn độ chính xác trên ảnh gốc.

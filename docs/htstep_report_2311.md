# HT-Step: cập nhật 20–23/11/2026


| Thành phần | Thông số |
|---|---|
| Visual feature | InternVideo2 tinh chỉnh trên Kinetics-400, mỗi giây một vector 768 chiều |
| Audio feature | BEATs, mỗi giây một vector 768 chiều |
| Văn bản bước | text encoder của InternVideo2, 512 chiều, 4958 bước, dạng "`<activity>: <headline>`" |
| Teacher embedding | OmniRetriever-HT (WAVE-7B + LoRA), 3584 chiều cho mỗi đoạn GT, tính từ 8 khung hình và âm thanh |
| Độ dài chuỗi | mọi video được resample về T = 256 bước |


**Thang đo**

| Thang đo | Đo cái gì | Cách tính |
|---|---|---|
| mAP | **Chất lượng tổng thể của danh sách dự đoán** (thang đo chính thức của HT-Step): tìm đủ các bước, khoanh đúng chỗ, không thừa, và đoạn đúng phải được xếp trên đoạn sai, tức điểm tin cậy phải đáng tin, kể cả khi so giữa các video. Tên bước chỉ dùng để lọc, không dùng khi ghép. Nhạy nhất với việc xếp hạng. | Bỏ các dự đoán có bước không thuộc recipe của video. Với mỗi activity, gộp mọi đoạn GT và mọi dự đoán của các video thuộc activity đó, rồi xếp dự đoán theo điểm. Dự đoán đúng khi trùng (tIoU ≥ ngưỡng) một đoạn GT chưa được ghép của cùng video; trùng lặp tính là sai. AP là diện tích dưới đường precision–recall. Lấy trung bình trên các activity và trên 5 ngưỡng tIoU 0.3:0.1:0.7 |
| R@0.5 | **Khả năng tìm đúng chỗ các bước**, không xét tên bước. Nếu biết video có n bước, n đoạn mô hình tin nhất khoanh trúng bao nhiêu bước thật? | Với mỗi video có n đoạn GT, lấy n dự đoán điểm cao nhất; tỉ lệ đoạn GT có IoU tốt nhất ≥ 0.5. Thang đo phụ, chỉ để theo dõi: bước có thật nhưng không được gán nhãn vẫn bị tính là trượt |
| mIoU | **Độ khớp biên** của các đoạn khoanh được, kể cả khi chưa đạt mức 0.5 | Trung bình IoU tốt nhất của mỗi đoạn GT, cùng cách lấy top-n như R@0.5 |
| Acc | **Khả năng gọi đúng tên bước**, tách khỏi phần định vị | Tỉ lệ đoạn GT được gán đúng bước, trong số các đoạn đã khớp với IoU ≥ 0.3 |
| ArtAcc | **Khả năng nhận ra video đang làm món gì** (recipe) khi không được cho trước | Tỉ lệ đoán đúng recipe trong 617 recipe |
| OmniCosC | **Embedding của student giống teacher đến đâu** ở phần riêng của từng đoạn. Trừ μ để bỏ phần chung mà teacher nào cũng có; đoán μ cho mọi đoạn được khoảng 0 | 100 · cos(ŝ − μ, t − μ), trung bình trên các đoạn GT |
| OmniR@1 | **Embedding của student có đủ đặc trưng để truy ra đúng đoạn của nó không**, tức dùng được cho truy xuất | Tỉ lệ đoạn mà teacher của chính nó gần student nhất, trong 2990 teacher của val; chọn ngẫu nhiên được khoảng 0.03 |

## 2. Dữ liệu

| | Bài báo (run14) | Hiện tại |
|---|---|---|
| Video train có feature k400 | 5826 | **7149** |
| Video train có teacher omni | 5431 | **6754** |
| val_seen có feature | 510 / 600 | 510 / 600 |



## 4. Kết quả


| Cấu hình | mAP 600 | @0.3 | @0.5 | @0.7 | mAP 510 | R@0.5 | mIoU | Acc | ArtAcc | OmniCosC | OmniR@1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bài báo: Bảng I và II (run14, dữ liệu cũ) | 26.73 | 37.72 | 27.41 | 14.42 | 30.99 | 36.09 | 34.45 | 70.06 | 59.80 | 73.86 | 69.90 |
| Gốc | 27.03 ± 0.21 | 38.57 | 27.26 | 14.44 | 31.30 ± 0.30 | 36.60 | 35.34 | 68.77 | 62.03 | 74.08 | 70.30 |
| **`iou_target='all'`** | **28.05 ± 0.16** | **39.68** | **28.88** | **14.91** | **32.42 ± 0.25** | **37.66** | **35.74** | **70.07** | **63.14** | **74.26** | **70.88** |

### Ví dụ: một video val_seen

![Ví dụ phát hiện event trên video "Make Wonton Soup"](figs/teaser_val_seen.png)

### Ví dụ: truy xuất bằng embedding của student

![Ví dụ truy xuất: embedding student tìm teacher embedding trong val_seen](figs/retrieval_val_seen.png)

### Tương quan giữa các teacher embedding

![Cosine giữa các teacher embedding của val_seen, trước và sau khi trừ μ](figs/teacher_cosine.png)

*Trung bình cosine trên 2990 đoạn val_seen, trước → sau khi trừ μ: cùng bước khác video 0.75 → 0.42; cùng activity khác bước
0.67 → 0.25; khác activity 0.56 → 0.00.*


## 5. So sánh với các công trình khác

| Phương pháp | Cách học | Tập chấm | @0.3 | @0.5 | @0.7 | TB |
|---|---|---|---|---|---|---|
| ActionFormer [htstep] | supervised | test seen | – | – | – | 25.4 |
| ActionFormer-T [htstep] | supervised | test seen | 36.9 | 26.5 | 15.3 | 26.3 |
| ActionFormer-T + pre-training HowTo100M [htstep] | supervised | test seen* | 41.2 | 30.8 | 18.3 | 30.2 |
| ED-VTG (arXiv 2510.17023) | supervised, MLLM | val seen | 48.9 | 31.5 | 18.0 | 32.5 |
| NaSVA (chạy lại trong [hsd]) | weakly supervised | val_seen (600) | 15.02 | 5.70 | 1.11 | 6.89 |
| BaGLM, InternVL2.5-8B [baglm] | training-free | val_seen (600) | 15.90 | 6.70 | 1.50 | 7.70 |
| UniTime-7B (trong [hsd]) | grounding câu | val_seen (600) | 19.92 | 11.48 | 5.52 | 12.27 |
| HSD, Qwen3-VL-8B [hsd] | training-free | val_seen (600) | 26.45 | 13.78 | 6.16 | 15.13 |
| Bài báo (run14) | supervised | val_seen (600) | 37.72 | 27.41 | 14.42 | 26.73 |
| Bài báo (run14) | supervised | val_seen (510) | 43.58 | 31.71 | 16.92 | 30.99 |
| **Bản mới (`iou_target='all'`)** | supervised | val_seen (600) | **39.68** | **28.88** | **14.91** | **28.05** |
| **Bản mới (`iou_target='all'`)** | supervised | val_seen (510) | **45.82** | **33.35** | **17.29** | **32.42** |

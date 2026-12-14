# Nhật ký các run huấn luyện (run1 – run24)

- Tập đánh giá của mọi run: val_seen, **510 video** có feature (trên tổng 600 video).
- mAP trong file này tính trên 510 video, trừ khi ghi "600 video".
- Mỗi run thường chỉ đổi một chỗ so với run làm mốc. Cột "So với" cho biết run làm mốc đó.
- Nguồn:
  - `experiments/results_20261115.csv` và `docs/report.md` cho run1–14.
  - `experiments/runs/DESKTOP-8PSQBN9-20261115-185351.json` và `ckpt/run15/eval_local.log` cho run15.
  - `ckpt/runN/train.log` (các dòng `config:` ở đầu log) cho run16–24.
  - `ckpt/seeds_official.txt` và `ckpt/colab_official.txt` cho mAP chính thức.

## 1. Dữ liệu huấn luyện của từng run

| Run | Video train có feature | Video train có teacher OmniRetriever | Số đoạn dùng để fit ridge | Thư mục feature |
|---|---|---|---|---|
| run1–13 | 5.826 (suy luận, không có log) | 5.431 (suy luận) | không có ridge, trừ run13 (không có log) | `datasets/` |
| run14, run15 | 5.826 | 5.431 | 33.445 | `datasets/` |
| run16–19 | 7.149 | 6.754 | 40.557 | `datasets/` (đã bổ sung video) |
| run20 | 5.826 | 5.431 | 33.445 | `datasets_old/` (bản dữ liệu của run14) |
| run21–24 | 7.149 | 6.754 | 40.557 | `datasets/` |

## 2. Thay đổi của từng run

| Run | Ngày | Máy, batch | Commit | So với | Thay đổi chi tiết | Config / tham số đổi |
|---|---|---|---|---|---|---|
| run1 | 14–15/11 | RTX 3060, 32 | 2d7b8f9 (dirty) | – | **Mốc so sánh.** <br>• SegmentContext lấy **trung bình** các điểm trong đoạn. <br>• Omni span head chỉ dùng **tầng 0** của pyramid. <br>• Loss omni gồm **KD (KL) + cos**. <br>• Article head dùng mean/max của tầng 0 (feat0). | mặc định |
| run2 | 15/11 | RTX 3060, 32 | 732d2cc | run1 | SegmentContext dùng **AttentionPool** (4 query) thay cho lấy trung bình. | – |
| run3 | 15/11 | RTX 3060, 32 | 2c005ff (dirty) | run2 | Thêm **InfoNCE cho omni**, hàng đợi 8.192 teacher làm negative. Dừng tay sau 4 epoch. | `loss_weight_omni_nce` 0,5, `omni_queue_size` 8192 |
| run4 | 15/11 | RTX 3060, 32 | ca0266a (dirty) | run3 | Omni span head lấy **cả 6 tầng** (504 điểm): thêm level embedding và AttentionPool trên mọi tầng. | – |
| run5 | 15/11 | RTX 3060, 32 | 0f75553 (dirty) | run4 | Giống run4. Dừng sau 1 epoch để chuyển sang A100. **Không dùng kết quả.** | – |
| run6 | 15/11 | A100, **64** | b3b3cb4 | run4 | • Gộp tính các span head theo batch (nhanh hơn, cùng phép tính). <br>• Article head lấy mean/max trên **cả 6 tầng**. | `batch_size` 64 |
| run7 | 15/11 | A100, 64 | fba7972 | run6 | Article head dùng **AttentionPool trên cả 6 tầng**. | `batch_size` 64 |
| run8 | 15/11 | A100, 32 | b42807d | run7 | Article head **quay về mean/max tầng 0** (feat0). Batch về 32. Dừng tay ở epoch 12. | `batch_size` 32 |
| run9 | 15/11 | A100, 32 | 9737021 | run8 | • Thêm **skip connection** cho omni (point head: conv 1×1 1024→3584; span head: linear trên trung bình đoạn). <br>• Khởi tạo **Xavier** cho mọi head. | – |
| run10 | 15/11 | A100, 32 | 3cc3dd4 | run9 | • Cos loss omni **trừ tâm μ** (trung bình teacher tập train). <br>• Omni head dự đoán **phần lệch quanh μ** (đầu ra × `omni_dev_scale` + μ). <br>• Lúc suy luận **ghép point head và span head**. | – |
| run11 | 15/11 | A100, 32 | d16d660 | run10 | **Bỏ khởi tạo Xavier**, quay về cách khởi tạo cũ. | – |
| run12 | 15/11 | A100, 32 | 31c7ef9 | run11 | Đổi augmentation cắt video khi train. | `trunc_thresh` 0,25, `crop_ratio` [0,95, 1,0] |
| run13 | 15/11 | A100, 32 | fc9b0bb | run12 | • Chuỗi dài hơn. <br>• Lúc suy luận **ghép ridge regression** (x 4.608 chiều, λ = 3000) với omni head. | `max_seq_len` 320 |
| **run14** | 15/11 | A100, 32 | e790d42 | run12 | `max_seq_len` về 256 (giống run12), **giữ ridge** của run13. **Đây là mô hình (f) trong bài báo.** | `max_seq_len` 256, `trunc_thresh` 0,25, `crop_ratio` [0,95, 1,0] |
| run15 | 15/11 | RTX 3060, 32 | e790d42 (dirty) | run14 | **Tắt InfoNCE omni** (cả point head và span head; không dùng hàng đợi). Ablation để xem InfoNCE đóng góp gì. | `model.train_cfg.use_omni_nce=False` |
| run16 | 22/11 | A100 (Colab), 32 | – | run14 | Cấu hình run14, **dữ liệu 7.149 video**. Seed mặc định (1234567891). Là seed 1 của nhóm "base". | (dữ liệu mới) |
| run17 | 22/11 | A100 (Colab), 32 | – | run16 | Quality head dùng **`iou_target='all'`**: mọi điểm thật (không chỉ điểm dương) đều có target, target = IoU của đoạn dự đoán với GT gần nhất (đã detach). Là seed 1 của nhóm "iouall". Thư mục Colab: `exp1_iouall`. | `model.train_cfg.iou_target='all'` |
| run18 | 22/11 | A100 (Colab), 32 | – | run16 | Giữ `iou_target='pos'` nhưng **detach target IoU** (run14 không detach). Thư mục Colab: `exp1b_detach`. | `model.train_cfg.iou_detach=True` |
| run19 | 22/11 | A100 (Colab), 32 | – | run17 | `iou_target='all'` + **step scoring**: chấm điểm mọi cặp (điểm, bước của recipe), focal loss trên các bước; suy luận xếp hạng cặp (đoạn, bước). Thư mục Colab: `exp2_stepscore`. | `iou_target='all'`, `step_scoring=True` |
| run20 | 22/11 | A100 (Colab), 32 | – | run14 | `iou_target='all'` trên **dữ liệu 5.826 video** (`datasets_old`), để kiểm tra lợi ích của `iou_target='all'` có còn khi không đổi dữ liệu. Thư mục Colab: `exp3_iouall_olddata`. | `iou_target='all'`, `feat_folder`/`omni_emb_folder` = `datasets_old/...` |
| run21 | 23/11 | A100 (Colab), 32 | – | run16 | Giống run16, **seed 2**. Thư mục Colab: `s2_base`. | `init_rand_seed=2` |
| run22 | 23/11 | A100 (Colab), 32 | – | run16 | Giống run16, **seed 3**. Thư mục Colab: `s3_base`. | `init_rand_seed=3` |
| run23 | 23/11 | A100 (Colab), 32 | – | run17 | Giống run17 (`iou_target='all'`), **seed 2**. Thư mục Colab: `s2_iouall`. | `init_rand_seed=2`, `iou_target='all'` |
| run24 | 23/11 | A100 (Colab), 32 | – | run17 | Giống run17 (`iou_target='all'`), **seed 3**. Thư mục Colab: `s3_iouall`. | `init_rand_seed=3`, `iou_target='all'` |

Ghi chú:
- Cột "Commit" của run16–24 để trống vì `train.log` trên Colab không ghi commit. Code là bản sau commit e790d42, cộng các thay đổi chưa commit trong `libs/modeling/` (thêm `iou_target`, `iou_detach`, `step_scoring`).
- Tên thư mục trên Colab (`exp1_iouall`, `s2_base`, …) lấy từ dòng `Best mAP = … -> ./ckpt/<tên>/` ở cuối `train.log`. Run16 lưu vào `./ckpt/run1` trên Colab.

## 3. Kết quả từng run

- Run1–14: giá trị tốt nhất trên mọi epoch (theo `docs/report.md`); các cột có thể đến từ những epoch khác nhau.
- Run15: chấm lại checkpoint `model_best` trên máy (`eval_local.log`).
- Run16–24: mAP = "Best mAP" cuối log (chấm lại checkpoint tốt nhất); ArtAcc/OmniCosC/OmniR@1 lấy ở dòng epoch có đánh dấu `better mAP` cuối cùng trong `train.log`.
- \* run17: mAP 600 video suy ra từ trung bình 3 seed (28,05 × 3 − 27,98 − 28,24), không có log riêng.

| Run | Epoch đã chạy | mAP (510) | mAP (600) | ArtAcc | OmniCosC | OmniR@1 | Nhận xét |
|---|---|---|---|---|---|---|---|
| run1 | 11 | 30,83 | – | 61,57 | 71,84 | 51,84 | mốc |
| run2 | 12 | 30,89 | – | 59,22 | 71,86 | 52,37 | AttentionPool ngang trung bình |
| run3 | 4 | 26,21 | – | 55,69 | 66,76 | 54,18 | dừng sớm, không so được |
| run4 | 11 | 29,57 | – | 60,98 | 68,03 | 66,25 | OmniR@1 tăng mạnh (52 → 66), OmniCosC giảm |
| run5 | 1 | 18,90 | – | 15,69 | 57,71 | 37,39 | bỏ |
| run6 | 12 | 28,39 | – | 60,20 | 67,52 | 66,62 | |
| run7 | 11 | 28,59 | – | 56,67 | 67,63 | 67,09 | AttentionPool 6 tầng làm ArtAcc giảm |
| run8 | 11 | 29,98 | – | 61,18 | 68,15 | 66,69 | feat0 tốt hơn cho article head |
| run9 | 13 | 30,17 | – | 58,82 | 64,62 | 67,53 | đổi 2 thứ cùng lúc |
| run10 | 13 | 30,17 | – | 58,82 | 65,53 | 67,76 | |
| run11 | 12 | 30,44 | – | 59,80 | 65,94 | 68,86 | bỏ Xavier tốt hơn |
| run12 | 13 | 30,98 | – | 60,00 | 66,01 | 69,50 | augmentation mới giúp mAP |
| run13 | 11 | 30,25 | – | 61,57 | 73,98 | 70,74 | ridge nâng OmniCosC 66 → 74 |
| **run14** | 13 | **30,99** | 26,73 | 59,80 | 73,86 | 69,90 | **mô hình (f) của bài báo** (số chính thức trong bài báo) |
| run15 | – | 31,09 | 26,74 | 59,61 | 74,83 | 62,47 | bỏ InfoNCE: OmniR@1 giảm 69,9 → 62,5 |
| run16 | 12 | 30,96 | 26,79 | 61,76 | 73,85 | 68,93 | base, seed 1, 7.149 video |
| run17 | 12 | 32,18 | 27,93* | 63,33 | 74,22 | 70,77 | iouall, seed 1 |
| run18 | 15 | 31,96 | 27,59 | 63,14 | 74,26 | 70,47 | detach target IoU |
| run19 | 12 | 26,23 | 22,40 | 63,33 | 74,00 | 69,80 | step scoring làm mAP giảm mạnh (Acc tăng lên ~74) |
| run20 | 11 | 30,85 | 26,50 | 59,80 | 73,60 | 69,30 | iouall trên 5.826 video: ngang run14 (30,99) |
| run21 | 11 | 31,55 | 27,18 | 62,55 | 74,02 | 70,13 | base, seed 2 |
| run22 | 11 | 31,38 | 27,11 | 62,16 | 73,81 | 69,23 | base, seed 3 |
| run23 | 11 | 32,41 | 27,98 | 63,33 | 74,02 | 70,00 | iouall, seed 2 |
| run24 | 14 | 32,68 | 28,24 | 62,55 | 74,16 | 70,13 | iouall, seed 3 |

## 4. Tổng hợp 3 seed (dữ liệu 7.149 video)

| Nhóm | Run (seed 1 / 2 / 3) | mAP 510 video | Trung bình 510 | Trung bình 600 |
|---|---|---|---|---|
| base (`iou_target='pos'`, như run14) | run16 / run21 / run22 | 30,96 / 31,55 / 31,38 | **31,30** | 27,03 |
| iouall (`iou_target='all'`) | run17 / run23 / run24 | 32,18 / 32,41 / 32,68 | **32,42** | 28,05 |

- Trên 7.149 video, `iou_target='all'` tăng mAP khoảng +1,1 (cả 3 seed đều tăng).
- Trên 5.826 video (run20 so với run14, 1 seed) thì không tăng: 30,85 so với 30,99.

## 5. Những điểm còn thiếu

- Run1–13 không có log ghi số video train; con số 5.826 là suy luận từ ngày chạy (cùng ngày với run14).
- Run1–13 không có mAP 600 video (chưa chạy script chính thức).
- mAP 600 video của run17 là số suy ra, không có log.

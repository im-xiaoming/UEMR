# HT-Step article grounding: UniAV + chưng cất OmniRetriever

**Bài toán.** Cho một video hướng dẫn và recipe (danh sách các bước), mô hình tìm khoảng thời gian (t_s, t_e) của từng bước trong video. Mô hình cũng làm thêm hai việc:
- Đoán recipe của video, chọn 1 trong 617 recipe.
- Dự đoán cho mỗi đoạn một vector 3584 chiều gần với vector của OmniRetriever (teacher 7B). Vector này dùng cho truy xuất.

Toàn bộ tham số nằm trong [libs/core/config.py](libs/core/config.py). Nhật ký các run (run1–24) ở [documents/README.md](documents/README.md).

---

## Mục lục

1. [Kết quả](#1-kết-quả)
2. [Dữ liệu và feature đầu vào](#2-dữ-liệu-và-feature-đầu-vào)
3. [Mô hình](#3-mô-hình)
4. [Hàm loss](#4-hàm-loss)
5. [Huấn luyện](#5-huấn-luyện)
6. [Suy luận (hậu xử lý)](#6-suy-luận-hậu-xử-lý)
7. [Đánh giá và độ đo](#7-đánh-giá-và-độ-đo)
8. [Chạy code](#8-chạy-code)
9. [Công cụ chuẩn bị dữ liệu](#9-công-cụ-chuẩn-bị-dữ-liệu)
10. [Sơ đồ thư mục](#10-sơ-đồ-thư-mục)

---

## 1. Kết quả

Tập đánh giá là val_seen. Có 510/600 video có feature; 90 video không tải được. Khi tính trên "600 video", 90 video thiếu feature bị coi là bỏ sót, giống cách chấm chính thức.

| Mô hình | Dữ liệu train | mAP (510) | mAP (600) | ArtAcc | OmniCosC | OmniR@1 |
|---|---|---|---|---|---|---|
| run14, mô hình (f) trong bài báo | 5.826 video | 30,99 | 26,73 | 59,80 | 73,86 | 69,90 |
| base, trung bình 3 seed | 7.149 video | 31,30 | 27,03 | – | – | – |
| `iou_target='all'`, trung bình 3 seed | 7.149 video | **32,42** | **28,05** | – | – | – |

Chi tiết từng run nằm ở [documents/README.md](documents/README.md) và [docs/report.md](docs/report.md).

---

## 2. Dữ liệu và feature đầu vào

| Đầu vào | Mô hình trích | Thiết lập | Kích thước | Code |
|---|---|---|---|---|
| Video | InternVideo2-1B, fine-tune K710→K400, f16 | 4 fps, cửa sổ 16 frame (~4 s), 224×224 | (số giây, 768), mỗi giây 1 dòng | [tools/pipeline/extract_features.py](tools/pipeline/extract_features.py) |
| Audio | BEATs của InternVideo2-6B-Audio | 16 kHz mono, 3 s quanh mỗi giây; bằng 0 nếu video không có audio | (số giây, 768) | [tools/pipeline/extract_features.py](tools/pipeline/extract_features.py) |
| Văn bản bước | Text encoder của InternVideo2-1B | chuỗi `"<activity>: <headline>"` cho 4958 bước, trừ đi vector trung bình | (4958, 512) | [tools/htstep_data.py](tools/htstep_data.py), [tools/iv2_text.py](tools/iv2_text.py) |
| Teacher omni | OmniRetriever `encode_av` (WAVE-7B + LoRA HT-Step) | 1 vector cho mỗi đoạn GT, gồm 8 frame và audio của cùng cửa sổ | (số đoạn, 3584), đã chuẩn hoá L2 | repo Omni-Retriever-Custom, nhánh `htstep-av-extract` |

### Dataset

[libs/datasets/htstep.py](libs/datasets/htstep.py), class [`HTStepDataset`](libs/datasets/htstep.py#L17)
- Đọc annotation và giữ các video thuộc split: [`_load_json_db`](libs/datasets/htstep.py#L87). Mỗi video có thêm:
  - `cand`: các bước của recipe;
  - `article`: chỉ số recipe, là nhãn cho article head.
- Đọc feature và chuẩn hoá L2 từng dòng: [`__getitem__`](libs/datasets/htstep.py#L147).
- Đưa mọi video về T = 256 điểm (`max_seq_len`).
- Tính trung bình teacher của tập train (μ): [`omni_teacher_mean`](libs/datasets/htstep.py#L127).
- Đọc vector bước và vector teacher: [`load_step_vectors`](libs/datasets/helper.py#L6), [`load_omni_segments`](libs/datasets/helper.py#L17).

### Augmentation

Khi train, video được cắt ngẫu nhiên bằng [`truncate_feats`](libs/datasets/data_utils.py#L22). Hai tham số:
- `crop_ratio` [0,95, 1,0]: độ dài cửa sổ cắt so với video.
- `trunc_thresh` 0,25: một đoạn GT chỉ được giữ nếu phần nằm trong cửa sổ đủ lớn.

### Nhãn huấn luyện cho từng điểm

- [`PointGenerator`](libs/datasets/loc_generators.py#L28) sinh 504 điểm của pyramid. Mỗi điểm gồm vị trí t, khoảng regression và stride.
- [`label_points`](libs/datasets/data_utils.py#L98) gán nhãn theo kiểu ActionFormer:
  - Một điểm là dương khi nằm trong một đoạn GT và độ dài đoạn hợp với tầng của nó (`regression_range`).
  - Nếu điểm nằm trong nhiều đoạn thì lấy đoạn ngắn nhất.
  - Nhãn gồm `gt_cls_labels` và `gt_offsets` (khoảng cách tới biên đầu và biên cuối).

---

## 3. Mô hình

Class [`EventCaptionTransformer`](libs/modeling/event_archs.py#L18). Hàm [`forward`](libs/modeling/event_archs.py#L124) đi theo các bước sau.

```
video (768) ─┐                                     ┌─ Event head ─────────── điểm "có sự kiện"
             ├─ Backbone hai luồng ─ Recipe        ├─ Boundary head ──────── khoảng cách tới biên + chất lượng (IoU)
audio (768) ─┘  pyramid 6 tầng      conditioning ──┼─ Embedding head ─────── vector bước 512 + vector omni 3584 (point-wise)
                (504 điểm, 1024 kênh)              ├─ SegmentContext ─────── chọn bước cho từng đoạn
                    │                              └─ OmniSpanHead ───────── vector omni cho cả đoạn (segment-wise)
                    └─ Article head (trước conditioning) ─── chọn recipe (617)
```

| Thành phần | Chức năng | Đầu vào → đầu ra | Code |
|---|---|---|---|
| **Backbone** (UniAV) | Mỗi luồng (video, audio) đi qua 2 conv embedding 768→512, rồi stem transformer, rồi 5 khối giảm mẫu. Hai luồng trao đổi thông tin bằng cross-attention ở mọi tầng. Kết quả là pyramid 6 tầng 256/128/64/32/16/8 = 504 điểm. | (B, 768, 256) ×2 → 6 tầng (B, 512, T_l) ×2 | [multimodal_backbones.py](libs/modeling/multimodal_backbones.py#L11), [blocks.py `TransformerBlock`](libs/modeling/blocks.py#L256), [`MaskedMHCA`](libs/modeling/blocks.py#L128) |
| Ghép hai luồng | Nối video và audio theo kênh | → 6 tầng (B, 1024, T_l) | [event_archs.py:136](libs/modeling/event_archs.py#L136) |
| **Recipe conditioning** | Cross-attention từ feature sang văn bản các bước của recipe: K = LN(EW) + O, F' = F + MHA(LN(F), K, K). Lớp out_proj khởi tạo bằng 0, nên lúc đầu feature giữ nguyên. | 6 tầng (B, 1024, T_l) + (B, C, 512) → cùng kích thước | [`ArticleCondition`](libs/modeling/heads.py#L293) |
| **Event head** | Mỗi điểm có phải thuộc một bước không. Gồm conv 1024→512→512 (kernel 3, LN, ReLU) rồi conv 512→1. Bias khởi tạo −log(99). Trọng số dùng chung cho 6 tầng. | → (B, 504) logit | [`EventHead`](libs/modeling/heads.py#L25) |
| **Boundary head** | Mỗi điểm dự đoán khoảng cách tới biên đầu và biên cuối (`bd`, đơn vị stride, ≥ 0, mỗi tầng có một `Scale` riêng), và điểm chất lượng IoU (`qu`) dùng để xếp hạng. | → (B, 504, 2) và (B, 504) | [`BoundaryHead`](libs/modeling/heads.py#L373), [`Scale`](libs/modeling/blocks.py#L338) |
| **Embedding head** | Mỗi điểm cho hai vector: (1) vector bước 512 chiều (`em`), cùng không gian với văn bản bước qua `clip_proj`; (2) **omni point-wise** 3584 chiều = μ + `omni_dev_scale` × (conv 512→3584 + skip 1×1 1024→3584), rồi chuẩn hoá. Head cũng trả về `raw0` (tầng 0, chưa chuẩn hoá) cho SegmentContext. | → (B, 504, 512), (B, 504, 3584), (B, 512, 256) | [`EmbedHead`](libs/modeling/heads.py#L63) |
| **SegmentContext** | Một vector cho mỗi đoạn để chọn bước. Gồm span = AttentionPool (4 query) trên `raw0`, glob = trung bình cả video, pos = vị trí tương đối (2 số). Nối thành 1026 chiều, qua MLP (lớp cuối khởi tạo 0), cộng residual với span, rồi chuẩn hoá. | `raw0` + đoạn (B, N, 2) → (B, N, 512) | [`SegmentContext`](libs/modeling/heads.py#L258), [`AttentionPool`](libs/modeling/heads.py#L156), [`segment_masks`](libs/modeling/heads.py#L142) |
| **OmniSpanHead** (segment-wise) | Một vector omni cho cả đoạn, lấy từ **cả 6 tầng**: mỗi điểm cộng `level_emb` của tầng, qua AttentionPool (8 query), cộng skip (linear trên trung bình đoạn), nhân `dev_scale`, cộng μ, rồi chuẩn hoá. | 6 tầng + đoạn → (B, N, 3584) | [`OmniSpanHead`](libs/modeling/heads.py#L208) |
| **Article head** (recipe head) | Đoán recipe từ feature tầng 0 **trước** conditioning. Lấy mean và max theo thời gian (2048), qua MLP ra 512, chuẩn hoá. Vector recipe = txt(trung bình văn bản các bước) + `article_learned` (khởi tạo 0). Logit = scale · cos. | (B, 1024, 256) → (B, 617) | [`ArticleHead`](libs/modeling/heads.py#L326), [`set_step_pool`](libs/modeling/event_archs.py#L91) |
| **Ridge regression** | Ánh xạ tuyến tính dạng đóng: x = [mean, max trong đoạn, trung bình video] của feature k400+BEATs (4608 chiều) → teacher − μ, với λ = 3000. Fit một lần trên đoạn train, không lưu trong checkpoint. Chỉ dùng lúc suy luận. | (n, 4608) → (n, 3584) | [omni_ridge.py](libs/modeling/omni_ridge.py): [`segment_inputs`](libs/modeling/omni_ridge.py#L13), [`fit_omni_ridge`](libs/modeling/omni_ridge.py#L35), [`predict_omni_ridge`](libs/modeling/omni_ridge.py#L60) |
| Step scoring (tuỳ chọn, mặc định tắt) | Chấm điểm mọi cặp (điểm, bước của recipe) = σ(scale · cos(em, văn bản bước) + bias). | → (B, 504, C) | [event_archs.py:86](libs/modeling/event_archs.py#L86) |

Các khối cơ bản ([blocks.py](libs/modeling/blocks.py)):
- [`MaskedConv1D`](libs/modeling/blocks.py#L17): conv có mask phần padding.
- [`LayerNorm`](libs/modeling/blocks.py#L73).
- Position embedding sinusoid: [`get_sinusoid_encoding`](libs/modeling/blocks.py#L115).
- [`AffineDropPath`](libs/modeling/blocks.py#L376).

Đăng ký mô hình: [models.py](libs/modeling/models.py).

---

## 4. Hàm loss

Toàn bộ loss được tính trong [`event_losses`](libs/modeling/criterion.py#L29). Hàm dựng sẵn ở [losses.py](libs/modeling/losses.py). Trọng số nằm ở `model.train_cfg` trong [config.py](libs/core/config.py#L51).

| Loss | Head | Công thức / cách tính | Trọng số | Code |
|---|---|---|---|---|
| Event | Event head | Sigmoid focal loss (α = 0,25, γ = 2) trên mọi điểm thật. Nhãn là 1 nếu điểm thuộc một đoạn GT. Chia cho số điểm dương. | 1 | [criterion.py:64](libs/modeling/criterion.py#L64), [`sigmoid_focal_loss`](libs/modeling/losses.py#L12) |
| Regression | Boundary `bd` | DIoU 1D trên các điểm dương: 1 − IoU + (khoảng cách tâm / độ dài đoạn bao)². | 1 | [criterion.py:59](libs/modeling/criterion.py#L59), [`ctr_diou_loss_1d`](libs/modeling/losses.py#L49) |
| IoU-quality | Boundary `qu` | BCE. Với `iou_target='pos'` (mặc định, như run14): chỉ điểm dương, target = IoU với đoạn GT của chính nó. Với `'all'`: mọi điểm thật, target = IoU của đoạn nó dự đoán với GT khớp nhất (đã detach). `iou_detach` dùng để detach target khi chọn `'pos'`. | 1 | [criterion.py:67-74](libs/modeling/criterion.py#L67-L74), [`quality_targets`](libs/modeling/criterion.py#L10) |
| Step InfoNCE (point) | Embedding `em` | Cross-entropy của scale · cos(em, 4958 văn bản bước). Đáp án đúng là bước của đoạn chứa điểm. | 0,2 | [criterion.py:82](libs/modeling/criterion.py#L82), [`info_NCE_loss`](libs/modeling/losses.py#L8) |
| Span InfoNCE | SegmentContext | Giống trên, nhưng mỗi đoạn GT là một vector, so với 4958 văn bản bước. | 0,2 | [criterion.py:92-96](libs/modeling/criterion.py#L92-L96) |
| Article | Article head | Cross-entropy trên 617 recipe. | 0,5 | [criterion.py:99](libs/modeling/criterion.py#L99) |
| Omni KD | Point-wise và segment-wise | KL(softmax(t·Tᵀ/τ) ‖ softmax(s·Tᵀ/τ)) với τ = 0,05. T là các teacher trong batch. | 0,2 (mỗi head) | [`omni_distill_loss`](libs/modeling/losses.py#L136) |
| Omni cos (có trừ tâm) | Point-wise và segment-wise | 1 − cos(s − μ, t − μ). Trừ μ để chỉ phần riêng của từng đoạn được học. | 2,0 (mỗi head) | [`omni_distill_loss`](libs/modeling/losses.py#L136) |
| Omni InfoNCE | Point-wise và segment-wise | Cross-entropy của s · [teacher trong batch; hàng đợi 8192 teacher của các batch trước] / 0,05. Đáp án đúng là teacher của chính đoạn. Tắt được bằng `use_omni_nce`. | 0,5 | [`omni_distill_loss`](libs/modeling/losses.py#L136), [`TeacherQueue`](libs/modeling/losses.py#L112), [`omni_losses`](libs/modeling/losses.py#L172) |
| Step scoring (tuỳ chọn) | `em` | Focal loss trên mọi cặp (điểm, bước của recipe). | 1 | [criterion.py:105-119](libs/modeling/criterion.py#L105-L119) |

**Loss tổng** ([criterion.py:121-129](libs/modeling/criterion.py#L121-L129)):

```
L = L_event + 1·L_reg + 1·L_iou + 0,2·L_emb + 0,2·L_span + 0,5·L_article
  + Σ_{point, span} (0,2·L_KD + 2·L_cos + 0,5·L_NCE)  [+ 1·L_step nếu step_scoring]
```

---

## 5. Huấn luyện

| Hạng mục | Giá trị | Code |
|---|---|---|
| Vòng lặp chính | Train 1 epoch rồi đánh giá trên val_seen bằng mô hình EMA | [train.py `main`](train.py#L66) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4. Ba nhóm tham số: có decay, không decay (bias, LN, scale), và `clip_proj` (lr 3e-3) | [`make_optimizer`](libs/utils/train_utils.py#L38) |
| Lịch learning rate | Warm-up tuyến tính 2 epoch, sau đó cosine; cập nhật sau mỗi iteration. Tối đa 13 + 2 = 15 epoch | [`make_scheduler`](libs/utils/train_utils.py#L61), [lr_schedulers.py](libs/utils/lr_schedulers.py#L7) |
| Một epoch | forward → loss → backward → clip gradient (L2 ≤ 1) → step → cập nhật EMA | [`train_one_epoch`](libs/utils/train_utils.py#L94) |
| EMA | decay 0,999, tăng dần từ đầu (min(0,999, (1+n)/(10+n))). Đánh giá và checkpoint đều dùng trọng số EMA | [`ModelEma`](libs/utils/train_utils.py#L68) |
| Batch | 32 video mỗi GPU | [config.py](libs/core/config.py#L8) |
| Seed | `init_rand_seed`; huấn luyện tất định | [`fix_random_seed`](libs/utils/train_utils.py#L13) |
| Nhiều GPU | `torchrun` + DDP; chỉ process 0 đánh giá và lưu | [`setup_distributed`](train.py#L23) |
| Chuẩn bị trước khi train | Nạp pool 4958 văn bản bước, tính μ của teacher train, fit ridge | [train.py:106-116](train.py#L106-L116) |
| Checkpoint | `model_best.pth.tar` khi mAP tăng; `model_best_article.pth.tar` khi ArtAcc tăng | [train.py:169-173](train.py#L169-L173), [`save_checkpoint`](libs/utils/train_utils.py#L32) |
| Early stop | Dừng khi mAP, ArtAcc và OmniCosC đều không tăng ít nhất 0,3 trong 2 epoch (`--patience`, `--min_delta`) | [train.py:149-187](train.py#L149-L187) |
| Ghi lại run | Lưu config, git commit và số liệu từng epoch vào `experiments/runs/*.json` | [`RunRecord`](libs/utils/run_record.py#L23) |
| Đổi tham số không cần sửa file | `--set opt.epochs=8 model.train_cfg.iou_target='all'` | [`apply_overrides`](train.py#L39) |

---

## 6. Suy luận (hậu xử lý)

Hàm [`event_inference`](libs/modeling/postprocess.py#L89). Tham số nằm ở `test_cfg` trong [config.py](libs/core/config.py#L84).

1. **Điểm của đoạn:** score = σ(ev)^0,7 · σ(qu)^0,3 (`iou_power` = 0,3). [postprocess.py:111](libs/modeling/postprocess.py#L111)
2. **Lọc:** bỏ điểm có score < 0,05, giữ tối đa 200 × 5 điểm, bỏ đoạn quá ngắn (`duration_thresh`). [postprocess.py:134-145](libs/modeling/postprocess.py#L134-L145)
3. **Đổi điểm thành đoạn:** (t − d_start · stride, t + d_end · stride).
4. **Soft-NMS** không phân biệt lớp, σ = 0,75, giữ tối đa 200 đoạn mỗi video. [postprocess.py:147](libs/modeling/postprocess.py#L147), [nms.py `soft_nms`](libs/utils/nms.py#L27), [`batched_nms`](libs/utils/nms.py#L55)
5. **Chọn bước:** đưa từng đoạn qua SegmentContext, lấy log_softmax(scale · cos) trên C bước của recipe, chọn argmax. Nếu bật `article_soft`, mọi bước trong taxonomy đều tham gia, cộng thêm 0,5 · log p(recipe) từ article head. [postprocess.py:152-167](libs/modeling/postprocess.py#L152-L167)
6. **Đổi đơn vị sang giây:** (seg · stride + 0,5 · số frame) / fps. [postprocess.py:170-171](libs/modeling/postprocess.py#L170-L171)
7. **Vector omni của các đoạn GT:** gộp span, point, ridge thành student = normalize(normalize(span + point) + ridge). [`omni_gt_vectors`](libs/modeling/postprocess.py#L10)
8. Nếu bật step scoring, bước 1–5 được thay bằng [`step_scored_segments`](libs/modeling/postprocess.py#L52): xếp hạng theo cặp (đoạn, bước) và chạy soft-NMS riêng trong từng bước.

---

## 7. Đánh giá và độ đo

- Vòng đánh giá: [`valid_one_epoch`](benchmark/validate.py#L24).
- Các độ đo: [benchmark/metrics.py](benchmark/metrics.py).
- Mọi độ đo nhân 100; càng cao càng tốt.

| Độ đo | Đo cái gì | Cách tính | Code |
|---|---|---|---|
| **mAP** (độ đo chính) | Định vị đúng các bước (article grounding) | Bỏ dự đoán có bước không thuộc recipe. Với mỗi activity, xếp dự đoán theo score; mỗi dự đoán ghép với đoạn GT **cùng video**, chưa được ghép, có tIoU cao nhất, và là TP nếu tIoU ≥ ngưỡng (không so bước). Tính AP nội suy kiểu VOC, rồi lấy trung bình trên 5 ngưỡng tIoU (0,3–0,7) và trên các activity. | [`article_grounding_map`](benchmark/metrics.py#L27), [`voc_ap`](benchmark/metrics.py#L14) |
| R@0,3 / R@0,5 / R@0,7 | Độ khớp thời gian | Video có n đoạn GT thì lấy n dự đoán đầu. Với mỗi GT lấy IoU cao nhất; đếm tỉ lệ GT có IoU ≥ θ. | [validate.py:45-51](benchmark/validate.py#L45-L51), [`iou`](benchmark/metrics.py#L7) |
| mIoU | Độ khớp thời gian | Trung bình của các IoU cao nhất ở trên (không xét bước) | [validate.py:87](benchmark/validate.py#L87) |
| Acc | Gán đúng bước | Trong các GT có IoU cao nhất ≥ 0,3: tỉ lệ dự đoán có bước trùng bước GT | [validate.py:52-57](benchmark/validate.py#L52-L57) |
| CIDEr | Văn bản bước dự đoán so với văn bản GT | Chỉ tính trên các đoạn đã khớp (chỉ để tham khảo) | [cider.py](benchmark/cider.py#L19) |
| **ArtAcc** | Đoán đúng recipe | Tỉ lệ video có argmax của article head đúng recipe | [validate.py:64](benchmark/validate.py#L64) |
| **OmniCosC** | Student gần teacher đến mức nào | 100 · trung bình cos(s − μ, t − μ) trên các đoạn GT val. Nếu đoán μ cho mọi đoạn thì được ≈ 0. | [`omni_student_teacher_scores`](benchmark/metrics.py#L63) |
| **OmniR@1** | Có tìm lại được đúng đoạn bằng vector student không | Tỉ lệ đoạn mà teacher gần student nhất (trong mọi teacher val) chính là teacher của nó | [metrics.py:82-89](benchmark/metrics.py#L82-L89) |
| OmniCosC/R@1 theo phần | Đánh giá riêng span, point, heads, ridge | Cùng công thức, áp cho từng phần | [validate.py:79-82](benchmark/validate.py#L79-L82) |

**Chấm theo cách chính thức** (để so với các bài khác): [benchmark/eval_htstep.py](benchmark/eval_htstep.py). Script đọc file CSV dự đoán do `train.py --eval` ghi ra ([`write_predictions_csv`](benchmark/validate.py#L9)) và tính:
- mAP@0,3 / 0,5 / 0,7, mAP@[.3,.5,.7] và mAP (0,3:0,1:0,7) bằng code chính thức của HT-Step, chép nguyên từ [benchmark/evaluation/eval_article_grounding.py](benchmark/evaluation/eval_article_grounding.py): [`grounding_map`](benchmark/eval_htstep.py#L39).
- mAP riêng cho full match và partial match: [`query_types`](benchmark/eval_htstep.py#L58), [`keep_queries`](benchmark/eval_htstep.py#L68).
- R@1 step grounding (cách của VINA/MPTVA): [`recall_at_1`](benchmark/eval_htstep.py#L77).
- Mọi số đều tính trên cả 600 video và trên 510 video có dự đoán.

---

## 8. Chạy code

1. Cài đặt (Python 3.13, PyTorch 2.14):

       uv venv -p 3.13 .venv && source .venv/bin/activate
       uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu130 \
           --extra-index-url https://pypi.org/simple

2. Dữ liệu vào `datasets/`. Cần `HF_TOKEN` trong biến môi trường hoặc trong `.env`.
   - `annotations.json` và `taxonomy.csv` lấy từ [repo HT-Step](https://github.com/facebookresearch/htstep).
   - `step_emb_iv2j.npz` lấy từ HF `nguyenminh04/htstep-text-feats`.
   - Feature và vector omni: chạy `python tools/fetch_htstep.py`, rồi kiểm tra bằng `python tools/validate_htstep.py`.

3. Huấn luyện và đánh giá:

       python train.py                                         # 1 GPU, checkpoint vào ckpt/htstep/
       torchrun --nproc_per_node=4 train.py                    # nhiều GPU
       python train.py --output NAME --set opt.epochs=8        # đổi thư mục ra / ghi đè tham số
       python train.py --set model.train_cfg.iou_target='all'  # cấu hình tốt nhất hiện tại
       python train.py --eval ckpt/htstep/model_best.pth.tar   # chấm checkpoint, ghi *_val_seen.csv
       python benchmark/eval_htstep.py ckpt/htstep/model_best_val_seen.csv   # độ đo theo cách chính thức

   Trên Colab: `BRANCH=main bash tools/colab_train.sh setup`, sau đó `bash tools/colab_train.sh train NAME`. Script: [tools/colab_train.sh](tools/colab_train.sh).

Thời gian: khoảng 12–15 epoch, mỗi epoch khoảng 2,5–4,5 phút trên A100 (theo train.log run16–24).

---

## 9. Công cụ chuẩn bị dữ liệu

| Việc | Code |
|---|---|
| Tải feature, vector omni và vector văn bản từ HF | [tools/fetch_htstep.py](tools/fetch_htstep.py) |
| Kiểm tra dữ liệu, ghi báo cáo `datasets/validation_report.json` (`--report`) | [tools/validate_htstep.py](tools/validate_htstep.py) |
| Tạo vector văn bản cho 4958 bước | [tools/htstep_data.py](tools/htstep_data.py), [tools/iv2_text.py](tools/iv2_text.py) |
| Vector văn bản OmniRetriever (encode_text) cho từng bước | [tools/omni_step_text.py](tools/omni_step_text.py) |
| Tải video từ YouTube | [tools/pipeline/download_videos.py](tools/pipeline/download_videos.py), [tools/pipeline/refetch_unextracted.py](tools/pipeline/refetch_unextracted.py) |
| Tải các tar video từ HF theo chunk | [tools/pipeline/download_hf.py](tools/pipeline/download_hf.py) |
| Trích feature video + audio, upload lên HF theo chunk | [tools/pipeline/extract_features.py](tools/pipeline/extract_features.py), [tools/pipeline/run.sh](tools/pipeline/run.sh) |
| Script chạy trên Colab/Kaggle | [tools/pipeline/colab_dl_extract.sh](tools/pipeline/colab_dl_extract.sh), [colab_keepalive.sh](tools/pipeline/colab_keepalive.sh), [colab_watchdog.sh](tools/pipeline/colab_watchdog.sh), [kaggle_work.sh](tools/pipeline/kaggle_work.sh) |

---

## 10. Sơ đồ thư mục

```
train.py                  huấn luyện / đánh giá (điểm vào)
libs/core/config.py       mọi tham số
libs/datasets/            dataset HT-Step, đọc file, cắt ngẫu nhiên, nhãn từng điểm
libs/modeling/            backbone, các head, mô hình (event_archs.py), loss (criterion.py, losses.py),
                          suy luận (postprocess.py), ridge (omni_ridge.py)
libs/utils/               optimizer, lr scheduler, EMA, vòng train, NMS, ghi run
benchmark/                đánh giá: validate.py, metrics.py, cider.py, eval_htstep.py;
                          evaluation/ = code chấm chính thức của HT-Step (không sửa)
tools/                    chuẩn bị dữ liệu; pipeline/ = tải video + trích feature
experiments/              số liệu các run (results_*.csv, runs/*.json, colab_logs/)
docs/                     báo cáo, hình, slide
documents/                tài liệu bảo vệ, nhật ký run1–24
SSRC_template/            bài báo (LaTeX)
```

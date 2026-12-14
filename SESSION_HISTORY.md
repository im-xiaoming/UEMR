# Lịch sử phiên làm việc với Claude Code (13/11 – 14/12/2026)

AI hoặc người tiếp quản project nên đọc file này trước khi làm việc. File tóm tắt một phiên hội thoại rất dài: khoảng 656 lượt yêu cầu, ngữ cảnh bị nén 25 lần.

| Cần gì | Đọc ở đâu |
|---|---|
| Kiến thức về code: mô hình, loss, độ đo, cách chạy | [README.md](README.md) |
| Thay đổi và kết quả của từng run (run1–24) | [documents/README.md](documents/README.md) |
| Chi tiết kỹ thuật của từng giai đoạn: lệnh, tên file, hàm, lỗi đã gặp, con số | [session_segments/s01.md … s25.md](session_segments/). Đây là bản tóm tắt gốc lúc nén ngữ cảnh, đã che email và token. |
| Transcript đầy đủ, khoảng 300 MB, chỉ có trên máy này | `C:\Users\PC\.claude\projects\c--HanLi-Retriever\3f5dc686-48ce-42fc-bc69-31dc111a811f.jsonl` |

> Các mục "Pending / Next step" trong `session_segments/` là trạng thái **lúc đó**, không phải việc đang chờ. Chỉ mục 8 của file này là danh sách việc còn mở.

---

## 1. Quy tắc làm việc với người dùng (bắt buộc)

### 1.1 Giao tiếp
- Trả lời bằng tiếng Việt và **giữ nguyên thuật ngữ tiếng Anh**: backbone, head, recipe, embedding, distillation…
  - Từ thông thường thì dịch hết sang tiếng Việt. Người dùng từng yêu cầu quét cả bài báo để dịch các từ không phải thuật ngữ.
  - Trên slide: "cái nào tiếng Việt thì nên tiếng Việt, cái nào tiếng Anh thì nên tiếng Anh".
- Viết ngắn gọn và dùng bảng.
  - Ghi **số thật**, ví dụ "5.826 video / 7.149 video". Không ghi kiểu "dữ liệu cũ/mới".
  - Chú thích hình và công thức phải ngắn, dùng ký hiệu thay cho con số dài.
- Người dùng gõ "báo cáo" (hoặc "bao cao") nghĩa là muốn biết tiến độ việc đang chạy, thường là tải hoặc trích xuất trên Colab.
- Người dùng thích lời giải thích dễ hiểu, kiểu "đưa qua attention", hơn là văn phong học thuật. Họ hay hỏi lại "chưa hiểu".

### 1.2 Git
- **Không tự ý commit** (feedback ngày 15/11).
  - Sửa xong thì để nguyên trong working tree.
  - Người dùng tự commit, xen giữa các lần sửa của AI. Ví dụ commit "run2", "update".
  - Chỉ commit hoặc push khi được bảo rõ. Ví dụ ngày 14/12 họ chọn "Commit tất cả lên main".
- Không rewrite history đã push nếu chưa hỏi.
  - Amend commit *chưa push* để sửa lỗi push file lớn đã làm 2 lần (`demo/cache/omni_index.npz`, `ckpt.rar`). Người dùng không phản đối.
- Trước khi xoá file, kiểm tra nó và hỏi lại người dùng.

### 1.3 Bí mật
- `HF_TOKEN` và `GITHUB_TOKEN` nằm trong `.env`. **Không bao giờ in ra.**
  - Không chạy `bash -x` với script có load `.env`.
  - Khi đọc log, lọc token bằng `sed -E "s/hf_[A-Za-z0-9]+/hf_***/g"`.
  - Khi cần đưa token lên Colab: ghi ra file tạm, upload, rồi xoá bản local ngay.
  - Trên Colab, token GitHub nằm ở `/root/.git-credentials`, token HF ở `/content/hf_token`.
- Không đưa email người dùng vào request gửi ra ngoài.

### 1.4 Phạm vi
- Phần **retrieval / UEMR** (Mục V bài báo, nhánh `chien`) là của bạn cùng nhóm Phan Công Chiến.
  - Không sửa phần này nếu không được yêu cầu.
  - Khi có câu hỏi về nó, người dùng từng chọn "hỏi lại Chiến trước".
- Người dùng tự sửa `docs/htstep_report_2311.md`.
  - Coi bản trên đĩa là bản đúng.
  - Không thêm lại những phần họ đã xoá.
- Người dùng không muốn có tùy chọn config thừa: "không tùy chọn, thay đổi hẳn luôn trong code". Ngoại lệ: cờ bật/tắt InfoNCE (run15) là do họ yêu cầu.

### 1.5 Slide
- **"Kêu làm slide nào thì làm slide ấy"**: chỉ sửa đúng các slide được nêu.
- Người dùng tự sửa deck giữa các lần yêu cầu, và có khi xoá slide. Trước khi ghi đè:
  1. `cmp` file hiện tại với bản AI xuất lần trước.
  2. Nếu khác, lưu bản sao `user_editN.pptx`.
  3. So sánh text (`slide_text.py`) và hình học (`geo.py`).
  4. Đưa mọi chỉnh sửa của họ vào `build.js` rồi mới build lại.
- Phong cách đã chốt:
  - Nền trắng, tối giản "như Apple".
  - Sơ đồ dạng block giống hình trong bài báo khoa học, đường mảnh, không nhiều màu.
  - Phần chữ ở đầu slide là ý chính, có gạch đầu dòng, chữ to: mục đích, tác dụng.
  - Công thức có ký hiệu, ví dụ ∈ R^{T×D}.

### 1.6 Tiến trình và công cụ
- Chỉ dừng process hoặc task do mình tạo. Classifier của auto-mode từng chặn `Stop-Process` với process khác.
- **Không tạo phiên Colab mới khi chưa được bảo.** Có lần AI tạo nhầm một phiên T4 và đã phải tắt ngay.
- Bash: không viết lệnh bắt đầu bằng `python -` mà không có stdin. Lỗi này làm treo 10 phút, đã xảy ra 2 lần. Hãy viết script ra file trong scratchpad rồi chạy kèm `</dev/null`.
- Heredoc trong bash dễ làm hỏng dấu `\` và `'''`. Script Python có backslash thì viết bằng tool Write.

Bộ nhớ lâu dài của Claude nằm ở `C:\Users\PC\.claude\projects\c--HanLi-Retriever\memory\`, gồm các file:
- `no-auto-commit`
- `htstep-test-server-closed`
- `office-tooling`
- `slide-edit-scope`
- `session-history-doc`

---

## 2. Project

- **Đề tài khoá luận IUH.**
  - GVHD: ThS. Trần Nhật Hoàng Anh.
  - Tác giả: Nguyễn Ngọc Minh (người dùng) và Phan Công Chiến.
  - Bài báo SSRC (tên do người dùng đặt): *"Grounding Recipe Steps in Long Instructional Videos with Audio-Visual Multi-Task Learning and LLM Distillation"*. Link code ghi trong bài: `github.com/im-xiaoming/instructional-step-grounding`.
- **Bài toán: HT-Step article grounding.**
  - Đầu vào: video hướng dẫn nấu ăn và recipe (danh sách bước).
  - Đầu ra chính: (t_s, t_e) cho từng bước.
  - Nhiệm vụ phụ 1: đoán recipe, chọn 1 trong 617.
  - Nhiệm vụ phụ 2: chưng cất embedding 3584 chiều từ teacher OmniRetriever (WAVE-7B + LoRA HT-Step) xuống student khoảng 137M tham số (136,5M, nhỏ hơn khoảng 51 lần).
- **Khung code:** gần ActionFormer. Trong bài báo đã bỏ tên UniAV, chỉ giữ 1 trích dẫn ở phần Backbone. Lớp mô hình là `EventCaptionTransformer`.
  - **Feature đầu vào:**
    - InternVideo2 `k400_f16`: 768 chiều, mỗi giây 1 dòng, fp16.
    - BEATs: 768 chiều.
    - Văn bản bước: `step_emb_iv2j.npz`, 512 chiều.
  - **Backbone two-stream:**
    - Mỗi luồng: Conv×2 → Transformer×3 → 5 khối Transformer có downsample.
    - Cross-attention giữa hai luồng.
    - Kết quả là pyramid 6 tầng, stride 1–32, T = 256 → P = 504 điểm, D = 1024.
  - **Recipe conditioning:** K = LN(EW) + O; F' = F + MHA(LN F, K, K); out_proj khởi tạo bằng 0.
  - **Các head** (dùng chung trọng số giữa các tầng):

    | Head | Cấu tạo |
    |---|---|
    | Event | focal loss, prior 0,01 |
    | Boundary | DIoU + quality, BCE |
    | EmbedHead | 512 chiều, cùng point-wise omni head 3584 có skip 1×1 |
    | SegmentContext | AttentionPool 4 query |
    | OmniSpanHead (segment-wise) | 6 tầng, AttentionPool 8 query, hidden 4096, cộng Linear(mean) |
    | Recipe head | dùng feat0, mean/max → MLP |

  - **Omni head:** dự đoán normalize(μ + α·r), với α học được, khởi tạo 0,01.
  - **Loss omni:** KL + 2·(1 − centered cos) + 0,5·InfoNCE, hàng đợi 8.192 teacher.
  - **Suy luận:**
    - Điểm đoạn = σ(event)^0,7 · σ(quality)^0,3.
    - Soft-NMS với σ = 0,75.
    - Ridge regression (λ = 3000, đầu vào 4.608 chiều = segment mean + segment max + video mean) được ghép vào: student = normalize(heads + ridge).
- **Chấm điểm:** test server HT-Step đã đóng (EvalAI 2082 hết hạn 31/01/2026, EvalAI 2205 không còn), nên **chỉ chấm được val_seen**.
  - 510/600 video có feature; 90 video YouTube đã mất, trong đó chỉ 5 video còn tải được.
  - Luôn báo cả mAP trên 510 video và trên 600 video. Với 600 video, 90 video thiếu bị tính là bỏ sót, theo `npos` của bộ chấm chính thức.
  - mAP chính thức là trung bình trên tIoU linspace(0,3, 0,7, 5). Có thêm @0,3, @0,5, @0,7 và @[.3,.5,.7] để so với HSD và BaGLM.
- **Hai chỗ bài báo ghi chưa chuẩn** (khi trình bày hãy dùng bản đúng):
  - Điểm đoạn là σ(ev)^0,7·σ(qu)^0,3, không phải tích thường.
  - cos(μ, teacher) đo được khoảng 0,75; bài báo và docstring ghi 0,80.

### Kết quả chốt

| Mô hình | Train | mAP 510 | mAP 600 | ArtAcc | OmniCosC | OmniR@1 |
|---|---|---|---|---|---|---|
| run14 = mô hình (f) trong bài báo | 5.826 video | 30,99 | 26,73 | 59,80 | 73,86 | 69,90 |
| base, TB 3 seed (run16/21/22) | 7.149 video | 31,30 | 27,03 | – | – | – |
| `iou_target='all'`, TB 3 seed (run17/23/24) | 7.149 video | 32,42 | 28,05 | – | – | – |

Số phụ của run14:
- Trên 600 video: mAP@0,3 / @0,5 / @0,7 = 37,72 / 27,41 / 14,42.
- Full match 29,92, partial match 22,47, R@1 37,96.
- Trên 510 video: 43,58 / 31,71 / 16,92.

So sánh trên val_seen, theo thứ tự @0,3 / @0,5 / @0,7 / TB:

| Phương pháp | Kết quả |
|---|---|
| TAN | 14,07 / 5,28 / 1,25 / 6,48 |
| UniTime-7B | 19,92 / 11,48 / 5,52 / 12,27 |
| HSD Qwen3-VL | 26,45 / 13,78 / 6,16 / 15,13 |
| BaGLM | 15,9 / 6,7 / 1,5 / 7,7 |
| ED-VTG | 48,9 / 31,5 / 18,0 / 32,5 |

Bảng `tab:sota` của bài báo ghi ActionFormer-T + HowTo100M là "test seen", nhưng ED-VTG ghi đó là val seen. Đây là điểm cần lưu ý.

---

## 3. Dòng thời gian chi tiết

Mỗi giai đoạn ứng với một file `session_segments/sNN.md` (sNN là bản tóm tắt viết **ở cuối** giai đoạn đó).

### Giai đoạn A: Hạ tầng, trích feature, dọn code (13–14/11, s01–s03)
- **Điều khiển Colab:**
  - Dùng `colab` CLI chính thức (`google-colab-cli`, cài qua uv), file thực thi ở `~/.local/bin/colab`.
  - SSH qua `~/.ssh/config`, Host `colab-a100`, ProxyCommand `colab.exe ssh --proxy-mode`. Khoá SSH là `~/.ssh/colab`.
  - Chỉ được 1 kết nối SSH cùng lúc; kết nối thứ hai bị HTTP 429. Trong lúc người dùng đang SSH thì dùng `colab exec`.
  - Phiên tự chết sau khoảng 25–30 phút không có lệnh exec, nên cần keepalive: script trên PC ghi log ra `logs/keepalive*.log`, muốn dừng thì tạo file `logs/keepalive*.stop`.
- **Trích feature tập test** (`nguyenminh04/htstep-test-videos` → `nguyenminh04/htstep-test-feats`):
  - Chạy bằng `tools/pipeline/test_feats_sync.py` và `colab_test_extract.sh`.
  - Đã xong test_seen và test_unseen. Vì không chấm được, tập test chỉ dùng cho kết quả định tính.
- **Dọn repo:**
  - **Omni-Retriever:** merge `htstep_lora` + `htstep-av-extract` vào main. Main cũ được backup thành `main-old` và ghi lại trong `docs/old_main.md` **của repo Omni-Retriever**.
  - **HanLi:** chỉ giữ `main`, `chien`, `htstep-test-extract`. Commit 1db76a7 và c8db04d của nhánh đã xoá vẫn khôi phục được bằng SHA.
- **Tải dữ liệu:** `GraceFeel/htstep-omni-av-best` (teacher LoRA, gồm 5.431 video train và 510 video val) và `nguyenminh04/htstep-feats-k400`.
- **Refactor (commit ef89258):**
  - Tách `event_archs.py` thành `criterion.py` (loss) và `postprocess.py` (suy luận).
  - Chuyển phần đánh giá vào `benchmark/`: `validate.py`, `metrics.py`, `eval_htstep.py`, `cider.py`.
  - Bỏ độ đo OmniCos.
  - Đã kiểm tra bằng smoke test: kết quả giống từng bit.
- **Điều tra test server:**
  - Server đã đóng.
  - Repo `afourast/htstep-challenge(-map)` chỉ chứa nhãn giả.
  - Đã soạn email gửi tác giả.
  - Thêm mAP@[.3,.5,.7] vào `eval_htstep.py` (commit bf61d95).
- **Môi trường:** cài torch CUDA (cu130) vào `venv`. RTX 3060 chạy khoảng 221–245 s/epoch.

### Giai đoạn B: Thử nghiệm mô hình run1–run15 (14–15/11, s04–s06)
- **SegmentContext:** thay trung bình bằng AttentionPool (run2).
- **InfoNCE cho omni:** dùng `TeacherQueue` 8.192 phần tử, che các candidate có cos > 0,999 (run3).
- **OmniSpanHead dùng cả 6 tầng**, thêm level embedding (run4).
- **Thêm lại `regression_range`**, vì commit run2 của người dùng đã xoá nó trong khi config vẫn truyền tham số này.
- **Gộp dữ liệu train+val** vào HF `nguyenminh04/htstep-train-val` (private).
  - Sau đó đóng gói lại thành `packed/*.tar` để Colab tải nhanh, khoảng 2 phút với `HF_XET_HIGH_PERFORMANCE=1`.
  - Lệnh: `hf download nguyenminh04/htstep-train-val --repo-type dataset --local-dir datasets`, rồi giải nén các tar.
- **Colab A100:**
  - Code nằm ở `/content/UniAV`, là git clone của repo HanLi.
  - Training bị nghẽn CPU do overhead khởi chạy kernel. Gộp các span head theo batch: từ 774 xuống 521 ms/iter, kết quả giống hệt (lệch ≤ 4e-16).
  - A100 thực ra không chậm hơn 3060 như người dùng nghĩ.
- **Article head:**
  - Đã thử AttentionPool trên 6 tầng (ArtAcc giảm), rồi quay về feat0.
  - Thử khởi tạo Xavier (run9): ArtAcc và OmniCosC giảm, nên quay lại khởi tạo cũ.
- **Nâng OmniCosC:**
  - Thêm skip 1×1, centered cos, dự đoán phần lệch quanh μ.
  - Ridge regression lúc inference (`libs/modeling/omni_ridge.py`): OmniCosC tăng từ 66 lên 74.
  - Phân tích trần: ridge riêng đạt 69,52; thêm text bước GT chỉ được +1,6.
- **Chốt run14** = run12 + ridge, `max_seq_len` 256 (run13 dùng 320 nên mAP kém hơn).
- **run15:** thêm cờ tắt InfoNCE. Khi tắt, OmniR@1 giảm từ 69,9 xuống 62,5.
- Viết `docs/report.md`. Kết quả lưu ở `experiments/results_20261115.csv` và `experiments/colab_logs/`.

### Giai đoạn C: Bài báo LaTeX (15/11, s06–s07)
- Viết `SSRC_template/htstep_paper.tex` từ template IEEE của IUH-FIT.
  - Abstract tiếng Anh, có bản tiếng Việt bên dưới.
  - Keywords, khối tác giả theo mẫu của cô: không ghi "ThS.", có đơn vị và email.
  - Phần giới thiệu nêu OmniRetriever và ActionFormer.
  - Related work dài vừa phải.
- Hình TikZ:
  - `fig_backbone.tex`, `fig_recipe_cond.tex`, `fig_heads.tex`.
  - `fig_teaser.pdf`: video `4rrIFuQ1vgI` "Make Wonton Soup", GT màu đỏ, dự đoán màu xanh.
  - Hình cosine giữa các teacher.
- Bảng: in đậm giá trị top-1; chú thích `*` nằm ngoài bảng; giải thích 510/600 là do video YouTube bị mất.
- LaTeX Workshop trong VS Code: `.vscode/settings.json`, build pdflatex ×2 khi lưu.
- TinyTeX 2023 phải trỏ tới repo historic `tlnet-final` thì mới cài được gói.

### Giai đoạn D: Bổ sung dữ liệu, run16–24 (17–23/11, s07–s09)
- **Tải bù video HT-Step:**
  - Repo `nguyenminh04/htstep-videos` đã mất. Khôi phục bằng cách tải lại những video chưa trích, chia chunk r000–r084, dùng cookies YouTube.
  - YouTube chặn nhiều lần, phải đổi phiên Colab CPU (cpu2, cpu3).
  - Kết quả: 8.423 video trong danh sách, khoảng 6.932 video ok. Sau đó chạy retry 169 video, đẩy lên HF, xoá tar trùng.
- **Trích K400 và Omni** trên A100.
  - `GraceFeel/htstep-omni-av-best-missing` bổ sung teacher.
  - Kết quả: 7.149 video train có K400, 6.754 video có Omni. Danh sách 395 video thiếu Omni nằm ở `datasets/train_missing_omni_395.*`.
- **Train trên 7.149 video (run16):** mAP 30,96, không tăng so với run14.
- **Chẩn đoán trần** (mAP trên 510 video, baseline 30,96):

  | Giả định hoàn hảo | mAP |
  |---|---|
  | Nhãn bước đúng hết | 31,64 |
  | Biên đoạn đúng hết | 48,44 |
  | Xếp hạng đúng hết | 54,39 |

  - Quét `iou_power`: 0,3 là tốt nhất.
  - Kết luận: quality head là nút thắt.
- **Thí nghiệm:**
  - `iou_target='all'` (run17): mAP 32,18.
  - `iou_detach` (run18): 31,96.
  - Step scoring (run19): 26,23, hỏng.
  - `iou_target='all'` trên 5.826 video (run20): 30,85, không tăng.
  - Seed 2 và 3 (run21–24): mức tăng +1,1 là thật, cả 3 seed của `iou_target='all'` đều cao hơn cả 3 seed base.
- Viết `docs/htstep_report_2311.md` (và bản PDF), có hình teaser, retrieval, teacher cosine.

### Giai đoạn E: Word, slide, PDF học tập (30/11 – 06/12, s09–s18)
- **Review `REPORT.docx`:**
  - Tìm ra 16 vấn đề; người dùng chọn sửa các mục 1, 2, 4–11, 13, 15, 16. Bản sửa: `Downloads/REPORT_sua.docx`.
  - Thêm nhật ký làm việc: `REPORT_sua2.docx`.
- **Tooling Office:** dùng python-pptx và pptxgenjs, xuất PDF qua COM của PowerPoint/Word.
- **Các deck slide:**
  - `docs/slides/model_walkthrough.pptx`: 12 slide tĩnh.
  - `model_animation.pptx`: Morph theo kiểu video TikTok tối màu.
  - Sau đó chuyển sang `model_minimal_light.pptx`, nền trắng. Đây là deck chính, khoảng 29 slide:
    - input, feature, backbone, pyramid, concat;
    - "Inject text của recipe vào feature";
    - recipe head, event head, boundary head, SegmentContext, distillation;
    - các slide loss, tổng loss;
    - mỗi độ đo một slide (IoU, R@0,5, mIoU, Acc, mAP 2 slide theo kiểu bài của Jonathan Hui với ví dụ "luộc hoành thánh", ArtAcc, OmniCosC, OmniR@1);
    - bảng so sánh.
  - Mọi số liệu trên slide lấy từ run14 chạy trên `4rrIFuQ1vgI`: recipe Wonton 0,809; top-3 đoạn 198,5–203,0 / 181,9–196,3 / 165,6–180,1.
  - `Thuyet_trinh.pptx`: deck của người dùng. Yêu cầu là gộp nội dung vào trước slide của họ và bỏ hẳn ridge.
- **PDF học tập:**
  - `docs/huong_dan_project.pdf`: 23 trang về workflow, có câu hỏi tự kiểm tra.
  - `docs/phep_toan_va_do_do.pdf`: các phép toán và độ đo.

### Giai đoạn F: Script thuyết trình, hỏi đáp, review (10–13/12, s18–s21)
- **Colab:** CLI có lúc không xin được GPU (lỗi 503) trong khi xin trên web thì được.
  - Đã chuẩn bị `tools/pipeline/colab_extract_todo.ipynb` để chạy trên web.
  - Việc trích InternVideo2 cho 71 chunk còn lại chạy được một phần thì phiên chết, dữ liệu chưa đẩy lên HF bị mất.
  - Tốc độ: khoảng 83 video/giờ trên A100. Phần còn lại ước tính khoảng 53 giờ và khoảng 510 CU.
- **PDF script thuyết trình:** slide 16–27 của `slide_Bao_Cao_KL - Copy.pptx` và slide 15–16 của `slide_SSRC_30slide (1).pptx`. Slide 17 chuyển recipe conditioning thành sơ đồ khối có chú thích ngắn.
- **Review `REPORT_v3.pdf`:**
  - Nhóm A, nội dung: cos 0,80 với 0,75; nhánh 1×1 không được giới thiệu; số thời gian chạy lệch nhau; 510 với 512 video; 1.080 đoạn GT.
  - Nhóm B, số liệu: dùng nhầm "bước" thay cho "đoạn"; lỗi làm tròn; MB/MiB.
  - Nhóm C, trình bày: tên file .tex xuất hiện trong văn bản; cột bảng hẹp; thiếu số trang 94–110.
  - Nhóm D, nhật ký: ngày tháng sai, đoạn văn bị lặp.
- **Hỏi đáp lý thuyết:**
  - Input/output của từng head.
  - 504 điểm được ghép lại rồi mới đưa qua head (head dùng chung trọng số).
  - Công thức ArtAcc, OmniCosC (×100), OmniR@1, mAP, Acc, mIoU so với R@0,5.
  - Vì sao phải trừ μ.
  - Lúc train recipe head so cosine, lúc eval dùng logit.

### Giai đoạn G: Đóng gói để bảo vệ (14/12, s22–s25 và phần sau)
- **PDF:**
  - `docs/faq_bao_ve.pdf`.
  - `documents/tom_tat_de_tai.pdf`: làm gì, gồm những phần nào, kết quả.
  - `documents/cau_hoi_theo_tung_y.pdf`.
- **`documents/README.md`:** nhật ký run1–24 dạng bảng, ghi số video train thật của từng run.
- **Dọn repo:**
  - Xoá aux/out, `figures_preview/`, các file "- Copy.pptx", `tools/pipeline/todo_colab.csv`.
  - Commit 0b38c45 rồi push, theo yêu cầu.
- **Viết lại `README.md`:** liệt kê mọi tính năng, loss, độ đo, mô hình, quá trình train và đánh giá, kèm link tới code.
- **Demo FastAPI:**
  - Code: `demo/app.py`, `demo/index.html`, `demo/test_app.py`. Video mẫu nằm trong `demo/videos/` (7 video).
  - Upload video chỉ là hình thức; thực tế app dùng feature đã trích sẵn.
  - Hiển thị đoạn dự đoán có ảnh bìa, và phần **khuyến nghị đoạn từ video khác** dựa trên `demo/cache/omni_index.npz`.
  - Dự đoán trùng khớp với CSV của run24.
  - ONNX: chỉ trả lời về khả năng, chưa làm.
- **Sửa lỗi push file lớn:**
  - `demo/cache/` (300 MB) được thêm vào `.gitignore`.
  - `ckpt.rar` (24 GB) bị bỏ khỏi commit, `*.rar` thêm vào `.gitignore`. File vẫn còn trên đĩa.
- **Nhánh `run1`…`run24`:** khôi phục code của từng run. README mỗi nhánh chỉ ghi phần thay đổi so với run trước, kèm link tới dòng code.
- **TikZ:**
  - `SSRC_template/fig_architecture.tex`: toàn bộ mô hình.
  - `fig_head_style.tex` + `fig_head_{event,boundary,embedding,pointwise,segctx,segwise,recipe}.tex`.
  - Bản xem trước: `docs/figs/architecture.*`, `docs/figs/heads/`.
- **Biểu đồ:**
  - `docs/figs/data/d1–d6` và `stats.json`: số video còn lại qua từng bước lọc, độ dài video và đoạn, số đoạn mỗi video, đuôi dài recipe, vị trí bước, Full/Partial match.
  - `docs/figs/training/t1–t4`: đường huấn luyện run1/run4/run17/run19, loss từng phần của run4, tiến trình run1–24, so sánh 3 seed.
  - Script vẽ: `docs/figs/make_data_training_figs.py`.
- Viết file lịch sử này cùng `session_segments/`.

---

## 4. Trạng thái git (14/12/2026)

- Remote `origin` = `github.com/im-xiaoming/HanLi-Retriever`.
  - GitHub báo repo đã chuyển sang `im-xiaoming/UEMR`; chưa chạy `git remote set-url`.
- `main` đã push tới b8ac54e. Các nhánh khác: `chien`, `htstep-test-extract`, `run1`…`run24`.
- Code của các nhánh `runN`:

  | Nhánh | Code lấy từ |
  |---|---|
  | run1 | 2d7b8f9 |
  | run2 | 732d2cc |
  | run3 | 2c005ff |
  | run4, run5 | 0f75553 |
  | run6, run7 | b3b3cb4 / fba7972, `batch_size` 64 |
  | run8–run13 | b42807d, 9737021, 3cc3dd4, d16d660, 31c7ef9, fc9b0bb |
  | run14 | e790d42 |
  | run15 | e790d42 + config/criterion/losses từ b314eb6, `use_omni_nce` False |
  | run16–24 | 0b38c45 + default config tương ứng: `iou_target`, `iou_detach`, `step_scoring`, `datasets_old`, seed |

  - run1, run3, run4, run5 lúc chạy có thay đổi chưa commit, nên code trên nhánh chỉ là xấp xỉ.
- Chưa commit lúc viết file này:
  - `SESSION_HISTORY.md`, `session_segments/`
  - `docs/figs/make_data_training_figs.py`, `docs/figs/training/`
  - `docs/figs/data/` bị dòng `data/` trong `.gitignore` chặn → phải dùng `git add -f`.

---

## 5. Dữ liệu, checkpoint, HF

| Thứ | Ở đâu / số lượng |
|---|---|
| Nhãn | `datasets/annotations.json`: 17.472 video train + 600 val_seen. Các split khác (test_seen 600, test_unseen 1000, val_unseen 963) không có nhãn. |
| Recipe | `datasets/taxonomy.csv`: 617 recipe (activity + variation), 4.958 bước. "activity" là tên món; recipe = activity + variation. |
| Feature | `datasets/k400_feats/`: 7.659 file (7.149 train + 510 val). `datasets/omni_av_feats/`: 6.754 train + 510 val. Thống kê: train 43.144 đoạn, khoảng 793 giờ; val 2.990 đoạn. |
| Dữ liệu cũ | `datasets_old/` (trên Colab là symlink): 5.826 video train, 5.431 có teacher, ridge fit trên 33.445 đoạn. Dùng cho run20. |
| Checkpoint | `ckpt/runN/model_best.pth.tar`, cùng `model_best_article.pth.tar`. run14 có thêm CSV dự đoán val_seen và `_probs.pt` (không có xác suất recipe). |
| Log | run1–15: `experiments/runs/*.json` (`history`, `best`, `git`, `argv`) và `experiments/colab_logs/`. run16–24: `ckpt/runN/train.log`. Chấm chính thức: `ckpt/*official*.txt`. |
| HF repo của người dùng | `nguyenminh04/`: `htstep-train-val` (đóng gói), `htstep-feats-k400`, `htstep-feats`, `htstep-val-seen-feats`, `htstep-text-feats`, `htstep-test-feats`, `htstep-videos`, `htstep-test-videos`, `omni-adapters` |
| HF repo của Chiến | `GraceFeel/`: `htstep-omni-av-best`, `htstep-omni-av-best-missing`, `omni_lora_htstep`, `encode_omni`, `uemr-bench-yc2` |

---

## 6. Tài liệu đã tạo

| Loại | File |
|---|---|
| Bài báo | `SSRC_template/htstep_paper.tex` (+ fig_*.tex, fig_teaser.pdf). Các hình kiến trúc và head mới chưa chèn vào bài; muốn chèn thì cần `\usetikzlibrary{arrows.meta,calc,fit}`. |
| Báo cáo | `docs/report.md`, `docs/htstep_report.md`, `docs/htstep_report_2311.md/.pdf`, `docs/experiments_report.md`, `docs/BAO_CAO_KLTN_UEMR_CHOT.docx/.pdf` (bản chốt khoá luận), `docs/KET_QUA_UEMR.*` |
| Học và bảo vệ | `docs/huong_dan_project.pdf`, `docs/phep_toan_va_do_do.pdf`, `docs/faq_bao_ve.pdf`, `documents/tom_tat_de_tai.pdf`, `documents/cau_hoi_theo_tung_y.pdf` |
| Slide | `docs/slides/model_minimal_light.pptx` (deck chính, nền trắng), `docs/slides/Thuyet_trinh.pptx` (của người dùng). Script dựng slide (`build.js`) nằm trong scratchpad cũ, có thể đã bị xoá. |
| Hình | `docs/figs/`: teaser, retrieval, teacher_cosine, architecture, heads/, data/, training/ |

---

## 7. Môi trường máy

| Thứ | Cách dùng |
|---|---|
| Máy | Windows 10. Train trên RTX 3060 12 GB. Máy demo là MSI Modern 15 (Ryzen 7 5700U, 16 GB). |
| Train / eval | `venv\Scripts\python train.py --output runN [--set k=v ...] [--batch-size N]`<br>`train.py --eval ckpt/runN/model_best.pth.tar`<br>`python benchmark/eval_htstep.py <csv>` (bộ chấm chính thức, trên 600 video và trên các video có dự đoán) |
| Python phụ | `C:/Users/PC/AppData/Local/Programs/Python/Python311/python.exe`: python-pptx, pypdfium2, Pillow, matplotlib. Python này có lỗi SSL và thiếu filelock, nên HF dùng `uv run --no-project --with huggingface_hub`. |
| Encoding | Đặt `PYTHONIOENCODING=utf-8`. Khi chạy `python -I` thì dùng `sys.stdout.reconfigure(encoding='utf-8')` hoặc `-X utf8`. |
| Git Bash | Khi đưa đường dẫn `/content` cho `colab` CLI phải `export MSYS_NO_PATHCONV=1`. |
| Office | Không có LibreOffice. Xuất PDF qua COM: Word `ExportAsFixedFormat(path,17)`, PowerPoint `SaveAs(path,32)`. Chạy pptxgenjs với `NODE_PATH="$(npm root -g)"`. |
| LaTeX | TinyTeX, không có `standalone.cls`. Muốn render thử một hình thì bọc trong `article` + `geometry`. |
| Colab | Các lệnh: `colab new -s NAME --gpu A100`, `colab sessions`, `colab exec -s NAME -f file.py`, `colab upload`, `colab stop`. Script: `tools/pipeline/colab_*.sh`, `tools/colab_train.sh`. Phiên chết là mất dữ liệu chưa đẩy lên HF, nên phải đẩy HF định kỳ. |

---

## 8. Việc còn mở (chỉ làm khi được yêu cầu)

- Chèn hình TikZ kiến trúc và head vào `htstep_paper.tex`.
- Đổi remote sang `im-xiaoming/UEMR`.
- Thêm fastapi/uvicorn vào `requirements.txt` cho demo. Đổi demo sang ONNX nếu được yêu cầu.
- `demo/videos` (khoảng 67 MB) đang nằm trong git.
- Trích nốt InternVideo2 và Omni cho các video còn thiếu: 69–71 chunk, cộng 395 video train thiếu Omni. Phải hỏi trước khi mở phiên Colab.
- Gộp `Thuyet_trinh.pptx` vào deck minimal-light: đã bị ngắt giữa chừng ngày 10/12, chưa rõ đã xong chưa. Hỏi lại người dùng.
- Các hướng cải thiện đã đề xuất nhưng chưa làm:
  - reranker;
  - tinh chỉnh biên đoạn;
  - feature mạnh hơn;
  - transcript ASR cho phần omni;
  - ensemble nhiều seed;
  - thay ridge bằng MLP;
  - tải 5 video val còn tải được.

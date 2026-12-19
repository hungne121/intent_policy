# IA-ACT: chính sách cộng tác người–robot có nhận thức ý định (UR3e, MuJoCo)

Đồ án tốt nghiệp. Robot UR3e cộng tác với người trên bàn. Chính sách ACT (LeRobot) nhận thêm dự báo chuyển động người (ManiCast) để hành động **đón trước**. Hai cơ chế huấn luyện giúp chính sách dùng dự báo đúng cách:

- **DG** (che dự báo theo cửa sổ quyết định): ngoài các cửa sổ quyết định, dự báo bị che ngẫu nhiên, nên chính sách vẫn làm được khi mất dự báo.
- **AM** (lấy mẫu ưu tiên khung chuyển động): giảm trọng số các khung đứng yên, để chính sách học nhiều hơn từ đoạn có chuyển động.

Bộ đánh giá gồm 9 nhiệm vụ, chia 3 dạng tương tác: chỉ dẫn (I1–I3), cộng tác (C1–C3), cùng làm việc (W1–W3).

## Chạy demo

```bash
cd /home/hungdao/ur_ws/src/intent_policy
bash scripts/demo_9task.sh           # 9 nhiệm vụ lần lượt, tự chạy
bash scripts/demo_9task.sh C2        # một nhiệm vụ, bấm SPACE để bắt đầu, Q để thoát
```

Mô hình demo: IA-ACT R3A. Danh sách mô hình nằm ở `configs/demo_models.yaml`: `ours` = IA-ACT, `a_act`, `r_act`. Seed đã kiểm và cách xử lý khi gặp sự cố: [docs/HUONG_DAN_KIEM_TRA.md](docs/HUONG_DAN_KIEM_TRA.md).

## Bản đồ code (theo luồng: môi trường → dự báo → chính sách → huấn luyện → đánh giá)

| Phần | File | Nội dung |
|---|---|---|
| Môi trường | `intent_policy/envs/hrc_env.py` | `HRCEnv` (gym): quan sát 3 ảnh RGB 256 × 256, trạng thái 13 chiều, dự báo; bước 20 Hz |
| Cảnh và người | `intent_policy/sim/`, `intent_policy/scenarios/<task>.py` | Dựng cảnh MuJoCo, chuyển động người, kịch bản từng nhiệm vụ |
| Trình diễn | `intent_policy/experts/<task>_expert.py` | Expert sinh dữ liệu: nối tiếp (`observed`) và đón trước (`forecast`) |
| Dự báo người | `intent_policy/intent/manicast_intent.py`, `pif/` | ManiCast trực tuyến: 6 khớp chi trên, 10 mốc, tới 1 s |
| Dự báo sai lệch (N5) | `intent_policy/intent/forecast_fault.py` | Làm lệch dự báo cổ tay khi đánh giá |
| Mã hoá dự báo | `intent_policy/policies/forecast_token.py` | `StructuredForecastEncoder`: 60 token, mỗi token 10 đặc trưng (toạ độ, vị trí so với TCP, vận tốc, cờ) |
| Chính sách | `intent_policy/policies/hri_act/modeling_hri_act.py` | `HRIACTPolicy`: ACT mở rộng, ghép token dự báo vào encoder |
| Cửa sổ quyết định | `intent_policy/policies/decision_windows.py` | `decision_mask`: lấy cửa sổ từ nhật ký sự kiện của expert |
| Huấn luyện, DG, AM | `tools/train_policy.py` | DG: `non_decision_forecast_drop`. AM: `idle_sample_weight` (trong `frame_weights`) |
| Cấu hình mô hình | `configs/policy/` | `m0.yaml` (R-ACT), `m1_noh.yaml` (A-ACT), `ablation_scratch_1213/*.yaml` (Base, +DG, +AM, Uniform+AM, Full) |
| Đánh giá | `tools/eval_policy.py`, `intent_policy/eval/runner.py` | Vòng lặp kín, các điều kiện N1, mất dự báo (masked), N5, N6, N7 |
| Chỉ số | `intent_policy/benchmark/metrics.py` | CSR, OC, CT, TSync, Rsp, DSR, HCS, CFR |
| Bảng kết quả | `tools/std_report.py`, `tools/std_stop_rule.py`, `tools/expert_timing.py` | So theo cặp (McNemar, Wilcoxon), các bảng ở `outputs/official/thuc_nghiem/` |
| Demo | `tools/demo_live.py` | Mở cảnh MuJoCo, chạy chính sách theo thời gian thực |

## Lệnh chính

```bash
./run.sh -m tools.eval_policy --checkpoint outputs/official/models/IA-ACT_R3A --tasks I2 --seeds 300860 300861 --out outputs/tmp_eval
./run.sh -m tools.train_policy --policy-config configs/policy/ablation_scratch_1213/full.yaml --train-config configs/policy/train_m0m1.yaml ...
./run.sh -m tools.std_report            # sinh lại các bảng kết quả
./run.sh -m pytest tests -q             # test
./run.sh scripts/ho_so.py kiem          # đối chiếu sổ hồ sơ đề tài
```

`./run.sh` dùng Python của env `ur_bullet312`, có `.deps/` (mujoco, ...) trong `PYTHONPATH`.

## Thư mục

```text
intent_policy/  mã nguồn chính (envs, sim, scenarios, experts, intent, policies, benchmark, eval, data, shared)
pif/            bộ dự báo ManiCast
tools/          thu dữ liệu, dựng tập train, train, đánh giá, báo cáo, demo
configs/        cấu hình cảnh, nhiệm vụ, chính sách, huấn luyện, mô hình demo
scripts/        demo_9task.sh, ho_so.py
workstation/    kịch bản chạy trên máy thuê (RunPod)
tests/          pytest
docs/           hồ sơ đề tài (ho_so/), khoá luận (khoa_luan/), ảnh và video cho slide (slide_assets/), báo cáo (reports/)
outputs/        dữ liệu, checkpoint, kết quả (không vào git); đọc outputs/official/README.md trước
_archive/       code và video thử nghiệm cũ, không dùng cho lượt chạy chính thức
```

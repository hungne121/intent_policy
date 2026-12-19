# Hướng dẫn kiểm tra sản phẩm

Bản 1, 13/12/2026. Phần này chỉ gồm code và kết quả của lượt chạy chính thức. Mọi thứ khác đã chuyển vào `_archive/code_2026-12-13/` (danh sách trong `MOVED_FILES.txt`) và `outputs/_archive/`. Không có gì bị xoá.

## 1. Chạy trực tiếp một task

```bash
cd ~/ur_ws/src/intent_policy
./run.sh -m tools.demo_live --task I2
```

1. Cửa sổ MuJoCo mở ra, cảnh của task đã sẵn sàng: robot ở tư thế home, người đứng nghỉ.
2. Nhấn **SPACE** trong cửa sổ (hoặc **ENTER** ở terminal). Nhiệm vụ bắt đầu: người làm phần của mình, policy điều khiển robot theo thời gian thực (20 Hz).
3. Khi xong, terminal in kết quả: thành công hay không, CT, TSync, Rsp từng round, grade, khoảng cách nhỏ nhất robot–người.
4. Nhấn SPACE để chạy seed kế tiếp. Nhấn Q hoặc đóng cửa sổ để thoát.

Các lựa chọn:

| Muốn | Thêm vào lệnh |
|---|---|
| Task khác | `--task I1` (I1 I2 I3 C1 C2 C3 W1 W2 W3) |
| Mô hình khác | `--model a_act` hoặc `--model r_act` (mặc định `ours` = IA-ACT R3A) |
| Che dự báo (ablation) | `--forecast-condition masked` |
| Người đổi ý (N6) | `--task I3 --group N6 --variant switch_after_commit` |
| Dự báo sai (N5) | `--task C1 --group N5 --fault-type spatial_fault` |
| Người xâm nhập | `--task W1 --variant linger_in_tray` |
| Seed khác | `--seed 300905` (test 300900–300999) |

Các mô hình nằm ở `outputs/official/models/`, khai báo trong `configs/demo_models.yaml`. Trên laptop (GTX 1650), một lượt I2 dài 27 s chạy mất khoảng 23 s, tức theo kịp thời gian thực.

## 2. Cấu trúc code (chỉ phần chính thức)

| Bước | Lệnh / file |
|---|---|
| Mô phỏng, kịch bản, chuyên gia | `intent_policy/` (shared, scenarios, experts, envs, policies, benchmark, eval, data) |
| Thu dữ liệu | `tools/collect.py`, `tools/dagger_collect.py`; pod: `workstation/rent/run_collect_ds10.sh` |
| Dựng bộ train | `tools/build_train_set.py`, `tools/check_train_data.py`, `tools/validate_dataset.py` |
| Train | `tools/train_policy.py` (`configs/policy/*.yaml`, `train_m0m1.yaml`); pod: `run_main_train.sh`, `run_r3a_pod.sh`, `run_std_pod.sh` |
| Đánh giá | `tools/eval_policy.py` (chỉ số: `intent_policy/benchmark/metrics.py`); pod: `run_final2_pod.sh`, `run_ft3_pod.sh` |
| Ablation std-1213 | `tools/std_stop_rule.py` (bảng đủ chỉ số + luật dừng), `tools/rescore_dataset.py`, `tools/std_set_table.py` |
| Chạy trực tiếp | `tools/demo_live.py` |
| Hồ sơ quyết định | `docs/ho_so/`, `scripts/ho_so.py` |
| Kiểm thử | `./run.sh -m pytest tests -q` |

## 3. Kết quả chính thức

`outputs/official/`:

| Mục | Nội dung |
|---|---|
| `models/` | 3 mô hình của bảng chính: IA-ACT R3A, A-ACT-FT, R-ACT-FT |
| `ket_qua_bang_chinh/` | Bảng HRIBench-style 05/12 (N1, N5, N6, N7), báo cáo, CSV |
| `ket_qua_bang_chinh_tho/` | Log eval thô của bảng chính |
| `du_lieu_std_1213/` | Bộ chuẩn hoá std-1213: danh sách cặp, kết quả phát lại |
| `ablation_std_1213/` | Ablation 7 nhánh (đang chạy, 13/12) |

Dữ liệu train đầy đủ (train_set_full) ở Kaggle `ddhung884/hrc-ds10-train-set-full`.

## Kiểm tra demo 9 task (14/12/2026 03:25)

Chạy `tools.demo_live --smoke` với mô hình `ours` (IA-ACT R3A), policy trên CPU vì CUDA lỗi sau khi laptop ngủ. Cả 9 task chạy hết, không lỗi.

Seed mặc định 300900:
- 8/9 task thành công.
- W3 hết giờ.
- C2 thành công nhưng chấm hạng C (robot chạm người).

Seed nên dùng khi demo (đều thành công, hạng A):

| Task | Seed | CT (s) |
|---|---|---|
| I1 | 300900 | 9,3 |
| I2 | 300900 | 7,55 |
| I3 | 300900 | 10,2 |
| C1 | 300900 | 27,25 |
| C2 | **300901** | 38,45 |
| C3 | 300900 | 20,6 |
| W1 | 300900 | 29,1 |
| W2 | 300900 | 26,9 |
| W3 | **300903** | 18,8 |

Ví dụ: `./run.sh -m tools.demo_live --task W3 --seed 300903`.

Nếu `torch.cuda.is_available()` báo False, khởi động lại máy, hoặc thêm `--device cpu`. Trên CPU, policy vẫn chạy kịp thời gian thực.

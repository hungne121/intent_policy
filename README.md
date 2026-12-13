# Human-intention-aware robot policy (UR3e, MuJoCo)

Khoá luận: policy ACT (LeRobot) dùng dự báo chuyển động người (ManiCast) để hỗ trợ **sớm** và **biết sửa** khi dự báo sai, cho tương tác người–robot trên bàn. Bộ 10 task C1–C4, I1–I3, W1–W3.

Đọc [CLAUDE.md](CLAUDE.md) trước, rồi hồ sơ đề tài [docs/ho_so/README.md](docs/ho_so/README.md).

## Tổ chức

```text
configs/        controller/ experiments/ hrc/ human_motion/ policy/ scene/ pif/ (chỉ còn cấu hình ManiCast), layout.yaml, robot.yaml
intent_policy/  sim/ scenarios/ experts/ shared/ envs/ data/ intent/ policies/ benchmark/ eval/
pif/            config.py, forecast.py, utils.py: bộ dự báo ManiCast (phần còn dùng của PIF)
tools/          thu dữ liệu, dựng train set, train, eval, audit, pilot (từng việc một)
scripts/        ho_so.py (sổ hồ sơ đề tài), audit_hymotion_corpus.py, record_real.py
workstation/    kịch bản máy thuê RunPod (workstation/rent/)
tests/          pytest
docs/           ho_so/ hrc/ intent_act/ lo_trinh/ reports/ sim/ slides/ paper/ tong_hop/ (mẫu bài viết), _archive/ (tài liệu cũ)
outputs/        dữ liệu, checkpoint, kết quả (không vào git)
```

## Lệnh chính

```bash
./run.sh scripts/ho_so.py kiem          # đầu phiên: đối chiếu sổ hồ sơ
./run.sh -m pytest tests -q             # test
```

`./run.sh` chạy Python của env `ur_bullet312`, với `.deps/` trong `PYTHONPATH`.

Tài liệu cũ (PIF, pipeline v6, IntentACT v3.2, luận văn bản cũ, báo cáo tháng 10) nằm ở [docs/_archive/](docs/_archive/); sổ hồ sơ vẫn trỏ tới đó.

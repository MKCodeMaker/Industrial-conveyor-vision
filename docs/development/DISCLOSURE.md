# Development Context, Disclosures, and Licensing

## 1. Development Origin & Specification

The **Industrial Conveyor Vision System** prototype was originally developed for **Guardex AI Task 1** (Real-Time Conveyor Belt Monitoring System). That assignment context and the original staged engineering prompt pack are preserved in [`Guardex_Task1_Professional_Prompt_Pack.md`](Guardex_Task1_Professional_Prompt_Pack.md) and the evaluation reports under [`docs/evaluation/`](../evaluation/STAGE0_PROJECT_PLANNING.md) for full traceability.

---

## 2. Synthetic Data & AI Assistance Disclosure

- **Synthetic Development Footage (`data/conveyor.mp4`) & Test Fixtures:** All counting, throughput, and fixture error metrics in this repository were measured on the synthetic `2,160`-frame development clip (`data/conveyor.mp4`, excluded from Git) and deterministic synthetic test fixtures (`fixture_tracks` / synthetic planar transforms). **Genuine factory CCTV validation and physical ruler/tachometer speed accuracy evaluation remain pending.**
- **AI Coding Assistance:** AI coding assistance was used iteratively during architecture implementation, automated testing, and documentation review in accordance with assignment disclosure rules. Personal engineering analysis and reflections remain in [`ENGINEERING_REFLECTIONS.md`](ENGINEERING_REFLECTIONS.md) for author completion.

---

## 3. Software Licenses & Redistribution Notice

This repository does **not** grant a commercial license or assert production readiness. Review third-party licenses for all installed dependencies before commercial deployment or redistribution:

| Component | Package / Source | License Notes |
|---|---|---|
| Detection & Tracking | `ultralytics==8.4.231`, `yolo11n.pt` | **AGPL-3.0** (or commercial Ultralytics Enterprise license) |
| Vision & Optical Flow | `opencv-python==5.1.0.95` | **Apache-2.0** |
| Deep Learning Runtime | `torch==2.15.0` (CPU), `torchvision==0.29.2` | **BSD-3-Clause** |
| Numerical Arrays | `numpy==2.5.5` | **BSD-3-Clause** |
| Optional ONNX Tooling | `onnx==1.23.2`, `onnxruntime==1.32.0` | **Apache-2.0** / **MIT** |
| Config / Tracking / Tests | `PyYAML==6.0.4`, `lap==0.5.14`, `pytest==9.2.0` | Verify exact package metadata in `.venv` |

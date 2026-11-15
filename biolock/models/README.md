# Model files

All three are third-party networks, used as published. Nothing in this folder was trained for BioLock.

| File | What it does | Source | Licence |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | face box and five landmarks | OpenCV Zoo | Apache 2.0 (as stated by the OpenCV Zoo) |
| `face_recognition_sface_2021dec.onnx` | 128-number face embedding | OpenCV Zoo | Apache 2.0 (as stated by the OpenCV Zoo) |
| `antispoof_aenet.onnx` (optional) | probability that a face crop is a print, a screen or a mask | AENet checkpoint released with the CelebA-Spoof test code, https://github.com/Davidzhangyuanhan/CelebA-Spoof, converted unchanged by `tools/convert_aenet.py` | **non-commercial research and educational purposes only** (the CelebA-Spoof authors' terms) |

`antispoof_aenet.onnx` is **not** covered by the MIT licence of this project. It may only be used and passed on
under its authors' terms. The application works without it: delete the file (or set `"antispoof": "off"` in
`config.json`) and the passive check is simply not there. Anyone who wants to use BioLock commercially has to
remove it.

Citation for the network and its dataset:

> Y. Zhang, Z. Yin, Y. Li, G. Yin, J. Yan, J. Shao, Z. Liu. "CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset
> with Rich Annotations." ECCV 2020.

SHA-256 of `antispoof_aenet.onnx` as converted on 2026-11-14:
`124b739fc16a5b180a41ed2aa86c522886b67327aff9f331153efe034affbf7b`

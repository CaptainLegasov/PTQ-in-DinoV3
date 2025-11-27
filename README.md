# Post Training Quantization in DINOv3

This repository contains a collection of Jupyter notebooks for **quantizing large DinoV3 models**. The goal is to provide reproducible, modular, and benchmarkable quantization workflows for modern ViT architectures.

---

## Repository Contents

### 1. **DinoV3-ViT‑B/16 Quantization Notebook**

A complete workflow for quantizing the standard **ViT‑B/16** model using:

* Post‑Training Quantization (PTQ) techniques
* Per‑channel / per‑tensor quantization
* Weight‑only quantization strategies

---

### 2. **DinoV3-ViT‑7B/16 Quantization using Twin Uniform Quantization**

A specialized pipeline for extreme‑scale ViTs (7B parameters) using a **Twin Uniform Quantization (TUQ)** approach.
This includes:

* Dual‑interval uniform quantization
* Methods to preserve attention/MLP stability at ultra‑low precision

---

### 3. **Mixed Precision Quantization in DinoV3-ViT-7B/16**

A practical notebook demonstrating:

* Mixed precision allocation (INT8/INT4 where needed)
* Sensitivity analysis across layers
* Blockwise quantization strategies
* Memory‑efficient checkpoint handling
* Significant model size reduction from ~25GB to 5.6GB.

---


## Techniques Implemented

* Post‑Training Quantization (PTQ)
* PTQ4ViT
* Per‑channel quantization
* Blockwise quantization
* Twin Uniform Quantization
* Mixed Precision Quantization

---

## Results

* DinoV3-ViT‑B/16: ~1.46× reduction in weight storage.
* DinoV3-ViT‑7B/16: 25GB → **5.6GB** using Mixed Precision and blockwise quantization.

*(Actual results depend on runtime, calibration data, and quantization settings.)*


---


##  Citations

This project was inspired by and partially based on the methodology described in the following paper:

> **Zhihang Yuan, Chenhao Xue, Yiqi Chen, Qiang Wu, Guangyu Sun**.
> *PTQ4ViT: Post-training quantization for vision transformers with twin uniform quantization.*
> **European Conference on Computer Vision (ECCV), 2022.**
> [https://arxiv.org/abs/2111.12293](https://arxiv.org/abs/2111.12293)
---

## Contributions

Feel free to open issues or submit pull requests for:

* New quantization techniques
* Better evaluation harnesses
* Additional ViT variants
* Performance benchmarks

---

## License

This project is released under the MIT License.

---

##
Acknowledgments

Special thanks to open‑source ViT implementations and quantization tooling from:

* PyTorch Team
* Google Research (ViT)
* HuggingFace Transformers
* community researchers in model compression.

---

If you find this repository helpful, consider ⭐ starring it!


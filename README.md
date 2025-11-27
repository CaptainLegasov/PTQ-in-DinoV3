Post-Training Quantization for DINOv3
IE643 Course Project - Team CaptainLegasov
Author: Sumit (23B3313)
Overview
This repository contains implementations of Post-Training Quantization (PTQ) techniques for DINOv3 Vision Transformers. We explore both uniform INT8 quantization using the PTQ4ViT framework and novel mixed-precision (INT4/INT8) quantization for extreme model compression.
Key Results
ModelOriginal SizeQuantized SizeCompressionSpeedupDINOv3-ViT-B/16~330 MB~240 MB1.38×1.40×DINOv3-7B/1625 GB5.6 GB4.46×-
Repository Contents
1. ViT-B/16 INT8 Quantization Notebook

File: dinov3_vitb16_int8_quantization.ipynb
Description: Base PTQ implementation using PTQ4ViT framework
Techniques:

Twin uniform quantization for softmax and GELU activations
Hessian-guided metric for layer sensitivity
Grid search optimization for scaling factors


Dataset: Tiny ImageNet (1,000 calibration images)
Results: 1.40× speedup, 0.93 cosine similarity

2. ViT-7B/16 Twin Uniform Quantization Notebook

File: dinov3_7b16_twin_uniform_quantization.ipynb
Description: Applying PTQ4ViT to large-scale DINOv3-giant model
Techniques:

Twin uniform quantization for all activations
Per-channel INT8 weight quantization
Hessian-guided optimization


Model: DINOv3-giant (1B parameters)

3. Mixed-Precision Quantization Notebook

File: dinov3_7b16_mixed_precision_quantization.ipynb
Description: Novel mixed INT4/INT8 quantization approach
Key Features:

Layer-wise sensitivity mapping: INT8 for critical layers, INT4 for middle blocks
Block-wise streaming: Quantize and save one block at a time
Efficient INT4 packing: 2 values per byte
Memory-efficient: Handles 25GB model on 16GB RAM


Results: 4.46× compression (25 GB → 5.6 GB)

Quantization Strategies
Twin Uniform Quantization (PTQ4ViT)

Dual-range quantization for non-uniform distributions
Separate scaling factors for different value ranges
Hardware-efficient bit-shift operations

Mixed-Precision Strategy
INT8 Layers:
- First 5 and last 5 transformer blocks
- Projection layers (QKV proj, FC2, output)
- Normalization layers (LayerNorm)

INT4 Layers:
- Middle transformer blocks (6-18)
- QKV attention weights
- MLP FC1 and gate projections
Technical Highlights
Block-wise Streaming Quantization
pythonfor block_idx in range(total_blocks):
    # 1. Collect calibration activations
    activations = collect_block_input_activations(model, block_idx, calib_loader)
    
    # 2. Quantize block with mixed precision
    quantize_block_inplace(block, mixed_map_fn, block_idx, total_blocks)
    
    # 3. Save quantized block
    torch.save(block.state_dict(), f"block_{block_idx}_quant.pt")
    
    # 4. Clear cache
    torch.cuda.empty_cache()
INT4 Bit-Packing

Map signed [-7, 7] to unsigned [0, 15] by adding offset of 8
Pack two 4-bit values into one uint8 byte
50% storage reduction compared to byte-per-value

Requirements
torch>=2.0.0
torchvision
numpy
psutil
gradio (for demo interface)
Usage
Each notebook is self-contained and can be run on Kaggle or Google Colab with GPU support (recommended: Tesla P100 or better).
Quick Start

Clone the repository
Open desired notebook in Kaggle/Colab
Upload DINOv3 model weights or use torch.hub
Run all cells sequentially

Dataset
Tiny ImageNet

200 classes
100,000 training images
Native resolution: 64×64
Processed resolution: 224×224 (for DINOv3)
Calibration set: 1,000 images (5 per class)

Project Structure
.
├── dinov3_vitb16_int8_quantization.ipynb
├── dinov3_7b16_twin_uniform_quantization.ipynb
├── dinov3_7b16_mixed_precision_quantization.ipynb
├── README.md
└── figures/
    └── (visualization outputs)
Key Contributions

PTQ4ViT Implementation: Complete implementation of twin uniform quantization and Hessian-guided metrics for DINOv3
Mixed-Precision Strategy: Novel sensitivity-based INT4/INT8 assignment achieving 4.46× compression
Memory-Efficient Pipeline: Block-wise streaming enables quantization of billion-parameter models on consumer hardware
Robust Activation Handling: Auto-detection and reshaping of grouped embeddings for various DINOv3 architectures

Results Summary
INT8 Quantization (ViT-B/16)

Inference Time: 60ms → 43ms (1.40× speedup)
Memory Usage: 330MB → 240MB (27% reduction)
Embedding Similarity: 0.93 cosine similarity
Parameters Quantized: 190 tensors

Mixed-Precision (7B/16)

Model Size: 25GB → 5.6GB (4.46× compression)
INT8 Blocks: ~320MB each (10 blocks)
INT4 Blocks: ~180MB each (14 blocks)
Storage Overhead: <5% for scales and metadata

Future Work

 Accuracy evaluation on downstream tasks (ImageNet, ADE20K)
 True INT4/INT8 inference using TensorRT or custom CUDA kernels
 Activation quantization for further compression
 Learnable quantization parameters (QAT-lite)
 Extension to DINOv3-small and DINOv3-base models

References

PTQ4ViT: Yuan et al., "PTQ4ViT: Post-Training Quantization for Vision Transformers with Twin Uniform Quantization", ECCV 2022
DINOv3: Oquab et al., "DINOv3: Learning Robust Visual Features without Supervision", arXiv 2023
Vision Transformer: Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021

Citation
If you use this code in your research, please cite:
bibtex@misc{ptq_dinov3_2024,
  author = {Sumit},
  title = {Post-Training Quantization for DINOv3},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/CaptainLegasov/PTQ-in-DinoV3}
}
Acknowledgments

IE643 course instructors at IIT Bombay
Facebook Research for DINOv3 implementation
PTQ4ViT authors for the quantization framework
Kaggle for computational resources

License
This project is for educational purposes as part of IE643 course at IIT Bombay.

Contact: 23b3313@iitb.ac.in
Course: IE643 - Deep Learning Theory and Practice, IIT Bombay (July-Dec 2024)

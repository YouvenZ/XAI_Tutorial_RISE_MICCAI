# Multi-Modal Explainability (XAI) for Medical Imaging

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![Captum](https://img.shields.io/badge/Captum-XAI-green.svg)](https://captum.ai/)

**Workshop tutorial for RISE & MICCAI communities**  
*Author: Rachid ZEGHLACHE · AI Researcher*

> ⚠️ **All data in this tutorial is synthetic. No patient data is used.**

## 📋 Overview

Medical AI models increasingly fuse multiple imaging modalities (CT scans, MRI sequences, clinical records) to make high-stakes decisions. This workshop teaches you to **explain** such multi-modal models using [Captum](https://captum.ai/), PyTorch's interpretability library.

You will build three complete XAI pipelines:
- **TASK A**: Classification (Image + Tabular) → Label
- **TASK B**: Regression (Image + Image) → Score  
- **TASK C**: Segmentation (Image + Image) → Mask

All tasks use procedurally generated data with known ground-truth signal locations, enabling visual verification of explanations.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA-capable GPU (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/YouvenZ/XAI_Tutorial_RISE_MICCAI.git
cd XAI_Tutorial_RISE_MICCAI

# Create conda environment
conda env create -f environment.yml
conda activate xai_tutorial

# Or install dependencies manually
pip install torch torchvision captum numpy scikit-learn seaborn matplotlib
```

### Running the Tutorial

```bash
# Interactive notebook
jupyter notebook multi_modal_xai_tutorial.ipynb

# Or run as Python script
python multi_modal_xai_tutorial.py
```

## 📁 Repository Structure

```
.
├── README.md                          # This file
├── environment.yml                    # Conda environment specification
│
├── multi_modal_xai_tutorial.ipynb    # Main interactive tutorial (Jupyter)
├── multi_modal_xai_tutorial.py       # Python script version
├── generate_dataset.py                # Dataset generation utilities
├── xai_utils.py                       # XAI helper functions
│
├── cls_model.pt                       # Pre-trained classification model
├── reg_model.pt                       # Pre-trained regression model
├── seg_model.pt                       # Pre-trained segmentation model
│
└── tikz_figures/                      # Architecture diagrams & visualizations
    ├── architecture_task_a.tex
    ├── architecture_task_b.tex
    ├── architecture_task_c.tex
    ├── xai_introduction_part1.tex
    ├── ig_intuition_clean.tex
    └── ...
```

## 🎯 Learning Objectives

By the end of this workshop, you will:

1. **Understand XAI Taxonomy**: Gradient-based (Integrated Gradients, Saliency) vs. perturbation-based (Occlusion, LIME) methods
2. **Build Multi-Modal Pipelines**: Fuse imaging + tabular data, multiple image modalities
3. **Apply Captum Library**: Use attribution methods for classification, regression, and segmentation
4. **Validate Explanations**: Compare attributions against ground-truth signal locations
5. **Address Clinical Challenges**: Handle model uncertainty, feature importance, and deployment considerations

## 📚 Tutorial Contents

### Section 1: Environment Setup
- Dependencies installation
- Import configuration
- GPU setup verification

### Section 2: XAI Taxonomy
- Gradient-based methods (Integrated Gradients, GradCAM)
- Perturbation-based methods (Occlusion, LIME)
- Comparison and use cases

### Section 3: Utility Functions
- Model wrappers for Captum compatibility
- Visualization helpers
- Attribution computation utilities

### Section 4: Synthetic Data Generation
- Procedural dataset creation with known ground truth
- Signal embedding for verifiable explanations
- Multi-modal data fusion examples

### Section 5: TASK A — Classification (Image + Tabular)
- Brain MRI + clinical metadata → Disease label
- Integrated Gradients and Occlusion attribution
- Feature importance ranking

### Section 6: TASK B — Regression (Image + Tabular)  
- Multi-sequence MRI → Continuous severity score
- Cross-modal attribution analysis
- Quantitative validation metrics

### Section 7: TASK C — Segmentation (Image + Image)
- FLAIR + T1CE MRI → Tumor mask
- Pixel-level attribution maps
- Spatial explanation validation

### Section 8: Clinical Validation Framework
- Sanity checks and benchmarking
- Interpretation guidelines for clinicians
- Deployment best practices

## 🧪 Pre-trained Models

Three models are included for immediate experimentation:

| Model | Task | Input | Output | Accuracy |
|-------|------|-------|--------|----------|
| `cls_model.pt` | Classification | 64×64 image + 5D tabular | Binary label | ~95% |
| `reg_model.pt` | Regression | Two 64×64 images | Continuous score | MAE < 0.15 |
| `seg_model.pt` | Segmentation | Two 128×128 images | Binary mask | Dice > 0.85 |

## 🔬 Key Features

- **Zero Real Patient Data**: All datasets are procedurally generated
- **Verifiable Explanations**: Ground-truth signal locations enable quantitative evaluation
- **Production-Ready Code**: Modular utilities for integration into research pipelines
- **Comprehensive Documentation**: Inline comments and markdown explanations
- **TikZ Diagrams**: Publication-quality architecture and concept visualizations

## 🤝 Contributing

This is an educational resource. Suggestions and improvements are welcome:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📄 License

This tutorial is provided for educational purposes. Please cite appropriately if used in academic work.

## 🙏 Acknowledgments

- **Captum Team**: For the excellent XAI library
- **RISE & MICCAI Communities**: For supporting open medical AI education
- **PyTorch Team**: For the foundational deep learning framework

## 📧 Contact

**Rachid ZEGHLACHE**  
AI Researcher  
For questions or collaboration: [Open an issue](https://github.com/YouvenZ/XAI_Tutorial_RISE_MICCAI/issues)

---

**Happy Explainability! 🔍🧠**

# Coverless image steganography without text prompts using diffusion models (PFCIS)

Official reference implementation for the latent noise editing algorithms presented in *"Coverless image steganography without text prompts using diffusion models"*.

---

## 📖 Overview

Existing diffusion-based steganography methods rely on text prompts as keys or conditional guidance, which exposes the system to prompt guessing, high cover-secret visual similarity, and partial content exposure under mismatched keys.

**PFCIS** introduces a **prompt-free** coverless image steganography framework. By abandoning conditional text guidance and directly manipulating latent noise representations via shared symmetric keys, PFCIS provides:
- **Prompt-independent visual concealment** without manual prompt engineering.
- **Deterministic reversible latent operators** (noise shuffling, stepwise noising, noise flipping, and dual-key shuffling) compatible with pre-trained diffusion backbones without fine-tuning.
- **Reproducible research prototype**: this reference implementation uses PyTorch's deterministic `torch.Generator` (`manual_seed`) for reproducible latent editing rather than cryptographic encryption; security-critical deployments should replace the generator with a standard CSPRNG and unique per-image nonces.

---

## 🛠️ Project Structure

```text
PFCIS/
├── noise_editor.py      # Core symmetric-key governed latent noise editing algorithms
├── demo.py              # Self-contained evaluation and verification script
├── requirements.txt     # Python dependencies
├── LICENSE              # Open source license
└── README.md            # Documentation
```

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/riderda/PFCIS.git
cd PFCIS
pip install -r requirements.txt
```

### 2. Run Demo

To evaluate all four latent noise editing strategies (Noise Shuffling, Stepwise Noising, Noise Flipping, and Dual-Key Shuffling):

```bash
python demo.py
```

### 3. Noise Editing API Example

```python
import torch
from noise_editor import NoiseEditor

editor = NoiseEditor()
# Standard latent noise tensor in diffusion models (B, C, H, W)
latent_noise = torch.randn(1, 4, 64, 64)

# 1. Noise Shuffling (Spatial Permutation)
shuffled = editor.shuffle_tensor(latent_noise, seed=42, ratio=1.0)

# 2. Stepwise Noising (Diffusion Forward Noising Step)
noised = editor.add_stepped_noise(latent_noise, seed=42, ratio=0.97)

# 3. Noise Flipping (Sign Inversion)
flipped = editor.noise_flip(latent_noise, seed=42, ratio=0.02)

# 4. Dual-Key Shuffling Extension (Hierarchical Multi-Seed Permutation)
dual_shuffled = editor.shuffle_tensor_dual_key(
    latent_noise, seed1=42, seed2=100, ratio1=0.3, ratio2=0.7
)
```

---

## 📜 Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@article{chen2026coverless,
  title={Coverless image steganography without text prompts using diffusion models},
  author={Chen, Weida and Chen, Weizhe and Yan, Zhiguang and Yang, Hongyu and Kou, Zheng},
  journal={Scientific Reports},
  year={2026}
}
```

---

## 📄 License

This project is licensed under the Apache 2.0 / MIT License - see the [LICENSE](LICENSE) file for details.

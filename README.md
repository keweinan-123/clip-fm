# Med-CLIP Flow Matching

This repository implements an end-to-end medical image generation system inspired by [BLIP3o](https://github.com/JiuhaiChen/BLIP3o). The system combines Med-CLIP contrastive pretraining, a Flow-Matching Diffusion Transformer, and an SDXL-based CLIP-conditioned decoder to translate clinical text or structured conditions into realistic medical imagery.

## Components

- **Med-CLIP Training** (`medclip_fm/models/medclip.py`, `medclip_fm/training/medclip_trainer.py`): Pretrains a joint image-text encoder on DICOM/NIfTI images and associated clinical reports.
- **Flow-Matching Transformer** (`medclip_fm/models/diffusion_transformer.py`, `medclip_fm/training/flow_matching_trainer.py`): Learns continuous-time velocity fields that map text/clinical conditions to Med-CLIP semantic embeddings.
- **CLIP-Conditioned Decoder** (`medclip_fm/models/decoder.py`, `medclip_fm/training/decoder_trainer.py`): Uses an SDXL-style U-Net and VAE to reconstruct medical images from Med-CLIP embeddings.
- **Data Pipeline** (`medclip_fm/data/pipeline.py`, `medclip_fm/utils/dicom.py`, `medclip_fm/utils/nifti.py`, `medclip_fm/utils/text.py`): Handles preprocessing of DICOM/NIfTI volumes and report tokenization.
- **Evaluation & Safety** (`medclip_fm/evaluation/metrics.py`, `medclip_fm/evaluation/safety.py`): Provides quality metrics and artefact auditing tools tailored for medical imagery.

## Training Scripts

Three entry points in `scripts/` demonstrate how to train each module:

- `train_medclip.py` – Contrastive Med-CLIP pretraining.
- `train_flow_matching.py` – Flow-Matching Diffusion Transformer training (requires Med-CLIP embeddings).
- `train_decoder.py` – CLIP-conditioned decoder fine-tuning.

Each script expects prepared datasets of medical images (DICOM/NIfTI) and associated reports. Refer to the inline comments to plug in project-specific components such as pretrained backbones, Med-CLIP embedding functions, and diffusion schedulers.

## Safety Considerations

Generated medical images must undergo safety auditing before use. The provided `SafetyAuditor` can be adapted to enforce modality-specific artefact thresholds and compliance policies.

## Local setup

1. **Create a Python environment.** Python 3.9+ is recommended. Create and activate a virtual environment with `python -m venv .venv && source .venv/bin/activate` (Linux/macOS) or `py -m venv .venv && .venv\\Scripts\\activate` (Windows PowerShell).
2. **Install dependencies.** Install PyTorch that matches your CUDA stack, then install the remaining packages:

   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare data.**
   - Put DICOM series (directories or single `.dcm` files) or NIfTI volumes (`.nii` / `.nii.gz`) under a folder such as `data/images/`.
   - Create a line-aligned `reports.txt` that contains the radiology report or structured textual condition that corresponds to each image entry.
   - Optional structured metadata tensors can be passed through `MedicalImageDataset` if you extend the dataset wrapper.

### Built-in demo dataset (MedMNIST)

If you need a lightweight public dataset to validate the training stack before switching to institutional data, install the optional `medmnist` dependency (already listed in `requirements.txt`) and let the CLI download the requested subset automatically. For example, to pretrain on `pathmnist` (a pathology tile classification dataset) run:

```bash
python scripts/train_medclip.py --dataset medmnist --medmnist-subset pathmnist --total-steps 32 --batch-size 128
```

The command downloads the dataset to `data/medmnist/`, converts class labels into textual prompts, and resizes the tiles to the image resolution configured in `MedCLIPConfig`.

### Curated clinical datasets

For large-scale training, consider publicly available radiology corpora such as:

- [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) – Chest X-rays with free-text radiology reports.
- [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) – Chest X-rays annotated with 14 pathology labels.
- [MS-CXR-T](https://academictorrents.com/details/75b4b4c8f8f6447f7f3c9b31b9fa9c5f6a1ee7d7) – Chest X-rays paired with structured findings, supporting multi-label conditions.
- [BraTS](https://www.med.upenn.edu/cbica/brats2023/data.html) – Multi-modal brain MRI volumes with tumor segmentations suitable for conditional generation.

Each dataset ships with its own licensing and usage constraints; obtain approvals, decrypt where required, and convert the assets into the DICOM/NIfTI + report format consumed by `MedicalImageDataset`.

4. **Check GPU visibility (optional).** Confirm that PyTorch sees your GPU with `python -c "import torch; print(torch.cuda.is_available())"`.

## Running the training pipelines locally

> The CLIP-conditioned decoder and flow-matching scripts contain `NotImplementedError` placeholders for project-specific model wiring (e.g., loading a Med-CLIP encoder checkpoint or instantiating an SDXL U-Net). Replace these hooks before launching long runs.

## Usage workflow

Follow the steps below to exercise the entire stack from raw data through image synthesis. Each stage can be run independently, but running them sequentially ensures the downstream modules receive the checkpoints they expect.

1. **Ingest & preprocess data** – Use the guidance in [Local setup](#local-setup) to place DICOM/NIfTI studies and paired reports on disk. Optionally run `medclip_fm/data/pipeline.py` helpers to build cached tensors and tokenize the reports with `medclip_fm.utils.text.tokenize_report`.
2. **Train Med-CLIP** – Launch the contrastive pretraining script to produce text/image encoders:

   ```bash
   python scripts/train_medclip.py data/images reports.txt --total-steps 50000 --batch-size 64
   ```

   Store the resulting checkpoint path; later stages will import the saved encoders and projection heads.
3. **Fit the flow-matching transformer** – Edit `scripts/train_flow_matching.py` so that `clip_embedding_fn` loads the Med-CLIP checkpoint from step 2 and returns image/text embeddings for each batch. Then train the velocity field:

   ```bash
   python scripts/train_flow_matching.py data/images reports.txt --total-steps 100000 --batch-size 16
   ```

4. **Fine-tune the decoder** – Update `scripts/train_decoder.py` to build your SDXL U-Net + VAE stack and feed it the embeddings emitted by the flow-matching transformer. Train the decoder to map semantic embeddings back to pixels:

   ```bash
   python scripts/train_decoder.py data/images reports.txt --total-steps 75000 --batch-size 8
   ```

5. **Generate images** – After all checkpoints are available, instantiate `DiffusionTransformer` and `CLIPConditionedDecoder` in an interactive session or a custom script. Sample a clinical report, run it through the tokenizer and Med-CLIP text encoder, integrate the learned velocity field to obtain a semantic embedding, and finally decode the embedding into an image tensor. See the trainer scripts for reference wiring and reuse the `medclip_fm.training` utilities for batching and logging.
6. **Evaluate & audit** – Call `medclip_fm.evaluation.metrics.evaluate_batch` on generated samples versus a validation set and run them through `SafetyAuditor` to flag anomalies before sharing outputs.

### 1. Med-CLIP contrastive pretraining

```bash
python scripts/train_medclip.py data/images reports.txt --batch-size 8
```

This script builds a ResNet-50 image encoder and a Hugging Face text encoder defined in `MedCLIPConfig`. Modify the config or CLI arguments (e.g., `--total-steps` or `--image-resolution`) to match your compute budget. When using MedMNIST, omit the positional arguments and rely on the dataset flag instead.

### 2. Flow-matching diffusion transformer

After Med-CLIP training, expose a function that converts the mini-batch produced by `collate_samples` into semantic embeddings and inject it into `clip_embedding_fn` inside `scripts/train_flow_matching.py`. Then run:

```bash
python scripts/train_flow_matching.py data/images reports.txt --batch-size 4
```

The trainer expects the embedding function to return both conditioned and unconditioned context embeddings if you support classifier-free guidance.

### 3. CLIP-conditioned SDXL decoder fine-tuning

Wire up your SDXL U-Net + VAE stack inside `build_decoder()` in `scripts/train_decoder.py`, making sure it consumes embeddings from the Med-CLIP space. Provide the same embedding function used for the diffusion transformer and launch:

```bash
python scripts/train_decoder.py data/images reports.txt --batch-size 2
```

### 4. Offline evaluation and safety checks

Once checkpoints are produced, leverage `medclip_fm.evaluation.metrics.evaluate_batch` for quantitative metrics (FID-like scores, CLIP similarity) and `SafetyAuditor` for artefact screening. Extend the stubs to match institutional compliance requirements before releasing synthetic data.

## Quick Validation

The repository has been smoke-tested with `python -m compileall medclip_fm scripts` to ensure the package imports cleanly without executing any heavy training workloads.

## License

This project is provided for research purposes. Ensure compliance with institutional review boards and data governance policies before training on sensitive datasets.


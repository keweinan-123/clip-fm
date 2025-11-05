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

## Quick Validation

The repository has been smoke-tested with `python -m compileall medclip_fm scripts` to ensure the package imports cleanly without executing any heavy training workloads.

## License

This project is provided for research purposes. Ensure compliance with institutional review boards and data governance policies before training on sensitive datasets.


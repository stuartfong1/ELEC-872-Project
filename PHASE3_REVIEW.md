# Phase 3 augmentation training

The four augmentation configurations (baseline, Blur, ColorJitter, and both) use
the same ResNet50 architecture and a 10-epoch total training budget. The reported
Frontenac experiments were split into two jobs per configuration, with five
epochs in each job. Both stages use the same experiment name and checkpoint
directory. The second stage resumes from the rolling `last.pt` checkpoint,
restores the model, optimizer, completed epoch, best validation score, and
Python/PyTorch RNG state, and trains up to epoch 10.

The main `config/phase3_*.yaml` augmentation files describe the 10-epoch
settings. The exact split-stage settings are in `config/phase3_split/`, with
the resume checkpoint paths expressed relative to the repository root.
Checkpoint directories are configured in YAML; the data path can be supplied
at runtime.

Run from the repository root on an allocated GPU compute node, with a prepared
VGGFace2 train/val directory. For example, for Blur:

```sh
python -u train.py --config config/phase3_split/epochs_01_05/phase3_blur.yaml --data_dir /path/to/vggface2
python -u train.py --config config/phase3_split/epochs_06_10/phase3_blur.yaml --data_dir /path/to/vggface2
```

Run the second command only after the first completes successfully. Apply the
same procedure to the other augmentation configurations, using their own
checkpoint directories. For a fresh run, use an unused checkpoint directory
or archive outputs from the previous run. In addition to rolling `last.pt`,
the trainer saves checkpoints whenever validation Precision@1 improves.
Validation metric values are reported separately from LFW evaluation.

The LFW evaluation implementation and adversarial variants are included for
review. The completed training jobs covered the four augmentation conditions.

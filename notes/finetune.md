# Fine-tuning notes (M4.2 / M4.3)

Chosen on the **validation** split only (metric `val_recall_at_10`, hit rule `attribute`). The test split was not used for any choice. Validation numbers search the validation photos only, so they are not comparable with test-set scores; they compare epochs and settings with each other.

| run | learning rate | frozen | best epoch | pretrained (epoch 0) | best | gain | last epoch | overfitting signal |
|---|---|---|---|---|---|---|---|---|
| lr1e-5 | 1e-05 | none | 4 | 0.7477 | 0.9478 | +0.2000 | 0.9478 | yes |
| lr1e-5-freeze-text | 1e-05 | text | 4 | 0.7477 | 0.9350 | +0.1872 | 0.9350 | yes |
| lr1e-6 | 1e-06 | none | 4 | 0.7477 | 0.9179 | +0.1701 | 0.9179 | no |

## Facts worked out from the runs

- Best run: `lr1e-5` with val_recall_at_10 0.9478 at epoch 4 (+0.2000 over the pretrained model).
- Overfitting signal (validation loss rose while training loss kept falling): `lr1e-5`, `lr1e-5-freeze-text`
- Freezing the text encoder (`lr1e-5-freeze-text`) gave 0.9350 vs 0.9478 for full fine-tuning (`lr1e-5`) at the same learning rate: -0.0128.
- Lower learning rate 1e-06 (`lr1e-6`) gave 0.9179 vs 0.9478 at 1e-05 (`lr1e-5`): -0.0299.

## What I conclude (write this yourself)

- 

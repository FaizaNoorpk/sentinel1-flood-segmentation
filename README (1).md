# Flood Segmentation from Sentinel-1 SAR Imagery

Self-directed learning project.

## Question
Does a small U-Net map flood water better than a simple radar threshold, and does it need both radar bands (VV and VH)?

## Data
[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), hand-labelled chips, using the dataset's train, validation and test splits.

## Method
- **Baseline:** a pixel is water if VH is below a threshold chosen on the training set (-24 dB).
- **U-Net:** small U-Net trained for 40 epochs with random crops and flips. The model with the best validation IoU was kept. Two versions: VV+VH input and VH-only input.

## Results (test set, water class)

| Method | Input | IoU | F1 |
|---|---|---|---|
| Threshold | VH | 0.524 | 0.687 |
| U-Net | VH only | 0.639 | 0.780 |
| U-Net | VV + VH | 0.656 | 0.793 |

Both U-Nets clearly beat the threshold. Most of that gain remains when the U-Net sees only VH, which suggests it comes mainly from using neighbouring pixels rather than from the extra band. Each U-Net is a single run with one seed, so the 0.017 difference between them may be noise.

![Worst, median and best test chips](flood_examples.png)

In the Label column, white is no data, mid blue is not water and dark blue is water.

## Failure case: Paraguay_868895

| Method | Correct water (pixels) | False alarms | Missed water | IoU |
|---|---|---|---|---|
| U-Net (VV+VH) | 6730 | 3093 | 9057 | 0.36 |
| U-Net (VH only) | 6377 | 3322 | 9410 | 0.33 |
| Threshold | 6464 | 2911 | 9323 | 0.35 |

![U-Net errors](paraguay_error_map.png)

Blue is correct water, red is a false alarm and yellow is missed water.

The main error is missed water. For the VV+VH model, median VH was -27.0 dB for water it found, -20.8 dB for water it missed and -16.0 dB for land. The missed water therefore looks brighter in radar than the water the model found. The VH-only model gave very similar values. The reason is not known.

Untested possibilities: vegetation in water, mixed pixels, speckle, label errors (the optical image is cloudy) or a time difference between images.

## Limitations
- One training run per model, with settings not tuned.
- Only one failure case examined.
- The VV+VH and VH-only results differ by 0.017 IoU from single runs, so this difference is not established.

## Possible extensions
- Repeat with several random seeds.
- Examine more failure cases.
- Test other thresholds or a stronger model.

## How to run
Use Google Colab with a GPU. Run the commands at the top of `flood_unet.py` in one cell (without the leading `#`), then the rest of the script in another. For the VH-only version, set `BANDS = [1]` as described in the notebook.

## AI use
The code, the analysis steps and the draft of this README came from Claude (an AI assistant). I ran the experiments and the failure-case checks. I am still learning remote sensing.

## Reference
Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops.

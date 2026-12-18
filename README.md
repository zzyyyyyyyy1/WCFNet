# WCFNet

Official implementation of **WCFNet: From Frequency Cues to Detection Cues for Low-Light Object Detection**.

This release supports YOLOv3 and TOOD on ExDark and DarkFace through MMDetection. The separate RT-DETR implementation is not included.

## Method

WCFNet processes low-light images before the detector backbone.

- **WCFIM** (Wavelet-guided Cross-Channel Frequency Interaction Module) fuses spatial features with directional wavelet responses and cross-channel differences.
- **PCCM** (Prior-Aware Channel Conditioning Module) calibrates channels for prior estimation.
- **CGPM** (Coarse-Grid Prior Modulation Module) predicts an object-region prior from the calibrated features and uses it to modulate the original WCFIM output. Ground-truth boxes supervise the prior during training.

## Results reported in the paper

| Dataset  | Detector | mAP@0.5 (%) | Recall (%) | Configuration                               |
| -------- | -------- | -----------:| ----------:| ------------------------------------------- |
| ExDark   | YOLOv3   | 75.3        | 89.0       | [Config](configs/yolov3_wcfnet_exdark.py)   |
| ExDark   | TOOD     | 75.2        | 93.0       | [Config](configs/tood_wcfnet_exdark.py)     |
| DarkFace | YOLOv3   | 55.6        | 72.9       | [Config](configs/yolov3_wcfnet_darkface.py) |
| DarkFace | TOOD     | 72.0        | 85.2       | [Config](configs/tood_wcfnet_darkface.py)   |

These results are from Tables 1 and 5 of the manuscript. The supplied configs evaluate area-based AP with VOCMetric. Recall is shown here for reference.

## Installation

Prepare a compatible PyTorch, TorchVision, MMEngine and full MMCV environment using the [MMDetection installation guide](https://mmdetection.readthedocs.io/en/latest/get_started.html). The instructions below use the MMDetection 3.3.0 directory layout.

Clone both repositories into the same parent directory, then copy the WCFNet files into MMDetection. Run these commands in Bash.

```bash
git clone https://github.com/zzyyyyyyyy1/WCFNet.git
git clone --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git
cd mmdetection
python -m pip install -e .
cp ../WCFNet/configs/*_wcfnet_*.py configs/
cp ../WCFNet/mmdet/datasets/{dark_face,exdark_voc}.py mmdet/datasets/
cp ../WCFNet/mmdet/models/detectors/wcfnet*.py mmdet/models/detectors/
```

Keep the base configs and run all subsequent commands from the **MMDetection root**.

### Register the modules

In `mmdet/datasets/__init__.py`, add these imports before the existing `__all__` list.

```python
from .exdark_voc import ExDarkVocDataset
from .dark_face import DarkFaceDataset
```

Add `'ExDarkVocDataset', 'DarkFaceDataset',` inside the list.

In `mmdet/models/detectors/__init__.py`, add these imports before the existing `__all__` list.

```python
from .wcfnet import WCFNet
from .wcfnet_utils import WCFIM
```

Add `'WCFNet', 'WCFIM',` inside the list. The configs also import the detector via custom_imports. Remove obsolete FRBNet and WFIINet imports and exports if their source files have been removed. Keep unrelated entries.

## Data preparation

Both datasets require Pascal VOC-style XML annotations. Place `train.txt`, `val.txt` and `test.txt` alongside `JPEGImages/` and `Annotations/` in each dataset root. Use one entry per line. Images, annotations and split files are not bundled.

### ExDark

For fair comparison, we use the same training, validation, and test splits as [FRBNet](https://github.com/Sing-Forevet/FRBNet). To reproduce our experiments, reuse the original FRBNet split files without reshuffling the images or generating a new split.

Follow the ExDark preparation instructions in the FRBNet repository and place the prepared data under `data/ExDark_Data/`. Keep the image extension in each list entry. The loader appends `.xml` to the complete filename.

| List entry       | Image                       | Annotation                       |
| ---------------- | --------------------------- | -------------------------------- |
| `2015_00001.png` | `JPEGImages/2015_00001.png` | `Annotations/2015_00001.png.xml` |

The case-sensitive classes are Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People and Table.

### DarkFace

We split the 6,000 annotated images into training, validation, and test sets in a 3:1:1 ratio using a fixed random seed. Exact reproduction requires the same image lists. The training seed in each config does not generate the split.

Place the prepared data under `data/DarkFace/`. Use the class name `Face` and omit file extensions in the lists.

| List entry | Image              | Annotation          |
| ---------- | ------------------ | ------------------- |
| `1`        | `JPEGImages/1.png` | `Annotations/1.xml` |

## Training and evaluation

Each pair of commands trains a model and evaluates its final checkpoint. The configs reference COCO-pretrained detectors for initialization. Trained WCFNet checkpoints are not bundled. Adjust the checkpoint path if you change the work directory.

### YOLOv3 on ExDark

```bash
python tools/train.py configs/yolov3_wcfnet_exdark.py
python tools/test.py configs/yolov3_wcfnet_exdark.py work_dirs/yolov3_wcfnet_exdark/epoch_24.pth
```

### TOOD on ExDark

```bash
python tools/train.py configs/tood_wcfnet_exdark.py
python tools/test.py configs/tood_wcfnet_exdark.py work_dirs/tood_wcfnet_exdark/epoch_24.pth
```

### YOLOv3 on DarkFace

```bash
python tools/train.py configs/yolov3_wcfnet_darkface.py
python tools/test.py configs/yolov3_wcfnet_darkface.py work_dirs/yolov3_wcfnet_darkface/epoch_20.pth
```

### TOOD on DarkFace

```bash
python tools/train.py configs/tood_wcfnet_darkface.py
python tools/test.py configs/tood_wcfnet_darkface.py work_dirs/tood_wcfnet_darkface/epoch_12.pth
```

## Acknowledgements

This implementation builds on [FRBNet](https://github.com/Sing-Forevet/FRBNet) and [MMDetection](https://github.com/open-mmlab/mmdetection). We thank the authors for sharing their code and the ExDark and DarkFace teams for providing the datasets.

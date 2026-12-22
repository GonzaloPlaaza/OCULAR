# OCULAR: Open-source Collection of Unified Large-scale Artery-vein Retinae

OCULAR provides a harmonized large-scale dataset of retinal artery-vein (A/V) annotations and **OCULAR-Net**, a model trained to prioritize clinically relevant vascular biomarkers over pixel-wise overlap.  

**Paper:** [Beyond Dice: Clinically Meaningful Large-Scale Retinal Artery/Vein Segmentation](https://papers.miccai.org/miccai-2026-sat/paper/OMIA_030.pdf) (MICCAI 2026 Workshops, OMIA)

## Table of Contents
- [Dataset](#dataset)  
- [Pre-trained Model](#pre-trained-models)  
- [Installation & Dependencies](#installation--dependencies)  
- [Inference Pipeline](#inference)  
- [Training](#training)
- [Zone Extraction](#zone-extraction)
- [Release of New A/V Annotations](#release-of-new-artery-vein-annotations)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)  

---

## Dataset

OCULAR aggregates a diverse collection of publicly available retinal A/V datasets for **training**, **in-distribution (ID) testing**, and **out-of-distribution (OoD) evaluation**. 
Each block below corresponds to these splits.

![Distribution shifts across datasets](figures/distribution_shift.png)

*Figure 1. Illustrative retinal fundus images highlighting distribution shifts across datasets. **Left:** in-distribution (ID, green) examples from HRF, LES-AV, INSPIRE, and DRIVE used for model development. **Right:** representative out-of-distribution (OoD) images from near-OoD (TREND-AV, IOSTAR-AV, and MBRSET; yellow) and far-OoD (AV-WIDE, RAVIR; red) datasets showcasing substantial variability in imaging conditions, brightness, resolution, and field-of-view.*

Below, we provide links to the original datasets (*Download Dataset*). We also release processed field-of-view (FOV) masks (original resolution) and optic disc annotations (after cropping to the FOV and resizing so that the longer side is 1024 px, preserving the aspect ratio) whenever the original dataset did not provide them (*Download OD-FOV*). All of these are hosted in our Hugging Face dataset, [GonzaloPlaaza/OCULAR](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR). Leuven-Haifa, MBRSET, RAVIR and UNAF images are cropped to the FOV, so we don't provide masks either. 

---

### Training Datasets

| Dataset | N | Center | FOV | Resolution (px) | Region | Pathologies | Download Dataset | Download OD-FOV |
|--------|---|--------|-----|----------------|--------|-------------| ----------- | -------- |
| AVRDB | 100 | M,D | 45° | 1000×1054 | PK | HR | [[Link]](https://www.researchgate.net/publication/319165214_AVRDB_Annotated_Dataset_for_Vessel_Segmentation_and_Calculation_of_Arteriovenous_Ratio) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/AVRDB)
| DRIVE | 40 | M | 45° | 584×565 | NL | DR | [[Link]](https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/DRIVE)
| ENRICH | 111 | M,D | 45° | 1958×2196 | BE | -- | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/ENRICH)
| FIVES-AV | 75 | M | 45° | 1444×1444 | CN | -- | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/FIVES-AV)
| Fundus-AVSeg | 100 | M | 45° | 1280×1280 | CN | -- | [[Link]](https://figshare.com/projects/Fundus-AVSeg_A_Fundus_Image_Dataset_for_AI-based_Artery-Vein_Vessel_Segmentation/229986) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/Fundus-AVSeg)
| GAVE | 50 | M | 45° | 1536×1024 | CN | -- |[[Link]](https://zenodo.org/records/15081506) | --
| GRAPE | 86 | M,D | 50° | 1444×1444 | CN | G | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/GRAPE)
| HRF | 45 | M | 45° | 3504×2336 | DE | DR,G | [[Link]](https://www5.cs.fau.de/research/data/fundus-images/) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/HRF)
| INSPIRE | 15 | D | 30° | 1444×1444 | US | POAG | [[Link]](https://eye.medicine.uiowa.edu/inspire-datasets) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/INSPIRE)
| LES-AV | 22 | D | 30° | 1620×1444 | BE | G | [[Link]](https://figshare.com/articles/dataset/LES-AV_dataset/11857698) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/LES-AV)
| Leuven-Haifa | 240 | D | 30° | 1444×1444 | BE | G | [[Link]](https://rdr.kuleuven.be/dataset.xhtml?persistentId=doi:10.48804/Z7SHGO) | --
| MAGREBHIA | 69 | M,D | 30° | 1444×1444 | NAf | G |[[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/MAGREBHIA)
| MESSIDOR-AV | 66 | M | 45° | 1444×1444 | FR | DR | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/MESSIDOR-AV)
| PAPILA | 78 | D | 30° | 1444×1444 | ES | G | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/PAPILA)

---

### In-Distribution Test Datasets

| Dataset | N | Center | FOV | Resolution (px) | Region | Pathologies | Download Dataset | Download OD-FOV |
|--------|---|--------|-----|----------------|--------|-------------| ----------- | -------- |
| DualModal | 30 | M | 45° | 1024×1024 | CN | H | [[Link]](https://ieee-dataport.org/documents/dualmodal2019-dataset#files) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/DualModal) |
| UNAF | 15 | D | 45° | 1444×1444 | PY | DR | [[Link]](https://pvbm.readthedocs.io/en/latest/index.html#artery-veins-blood-vessel-segmentation-datasets) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/UNAF) |

---

### Out-of-Distribution Test Datasets

| Dataset | N | Center | FOV | Resolution (px) | Region | Pathologies | Download Dataset | Download OD-FOV |
|--------|---|--------|-----|----------------|--------|-------------| ----------- | -------- |
| AV-WIDE | 26 | M | 200° | 829×1531 | US | AMD | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/AV-WIDE)
| IOSTAR-AV | 30 | M,D | 45° | 1024×1024 | NL | -- | [[Link]](https://www.retinacheck.org/download-iostar-retinal-vessel-segmentation-dataset) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/IOSTAR-AV)
| MBRSET | 30 | M | 30° | 1444×1444 | BR | DR | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/MBRSET)
| RAVIR | 23 | D | 30° | 768×768 | US | DR,HR |[[Link]](https://ravirdataset.github.io/data/) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/RAVIR)
| TREND-AV | 48 | M | 45° | 1444×1444 | ME | H | [[Link]](https://huggingface.co/datasets/JonathanFhima/REYIA) | [[Link]](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/TREND-AV)

**Abbreviations:**  
M: macula-centered, D: optic disc-centered  
FOV: field of view  
DR: diabetic retinopathy, G: glaucoma, HR: hypertensive retinopathy  
POAG: primary open-angle glaucoma, AMD: age-related macular degeneration, ME: macular edema, H: healthy;

PK: Pakistan, NL: Netherlands, CN: China, BL: Belgium, UK: United Kingdom, US: United States of America, DE: Deutschland, 
PY: Paraguay, FR: France, ES: Spain, NAf: North Africa, BR: Brazil, CR: Croatia, IN: India, CAN: Canada, AUS: Australia.

---

## Pre-trained Models

### OCULAR-Net

Download the OCULAR-Net pre-trained weights from Hugging Face:

```bash
wget -P pretrained_weights/OCULAR-Net https://huggingface.co/GonzaloPlaaza/OCULAR-Net/resolve/main/OCULAR-Net.pth
```

- Model: `base_unet_repvgg_b3`
- Classes: background, artery, vein, crossings

### OCULAR-Net-nano (5-fold Ensemble)

Download the OCULAR-Net-nano ensemble weights from Hugging Face:

```bash
for f in 1 2 3 4 5; do
  wget -P pretrained_weights/OCULAR-Net-nano https://huggingface.co/GonzaloPlaaza/OCULAR-Net-nano/resolve/main/nano_f$f.pth
done
```

- Model: `base_unet_repvgg_a0`
- Classes: background, artery, vein, crossings

## Installation & Dependencies

Clone the repository and install dependencies:

```bash
git clone https://github.com/GonzaloPlaaza/OCULAR.git
cd OCULAR
pip install -r requirements.txt
```

## Inference

- **Images** (RGB format, already cropped) should be placed in:
  `data/images/`

- **Model weights** should be placed in:

  **OCULAR-Net**
  ```text
    pretrained_weights/OCULAR-Net/OCULAR-Net.pth
  ```
  
  **OCULAR-Net-nano (5-fold ensemble)**
  ```text
    pretrained_weights/OCULAR-Net-nano/
    ├── nano_f1.pth
    ├── nano_f2.pth
    ├── nano_f3.pth
    ├── nano_f4.pth
    └── nano_f5.pth
  ```

- **Run inference** with the full OCULAR-Net model:

```bash
  python inference.py \
      --input_dir data/images \
      --output_dir segmentations/ \
      --weights pretrained_weights/OCULAR-Net/OCULAR-Net.pth \
      --resize \
      --device cuda
```

- **Run inference** with the OCULAR-Net-nano ensemble:

```bash
  python inference.py \
      --input_dir data/images \
      --output_dir segmentations/ \
      --weights pretrained_weights/OCULAR-Net-nano/nano_f1.pth \
      --model_name base_unet_repvgg_a0 \
      --ensemble \
      --resize \
      --device cuda
```

---

## Training

`train.py` is now available to train A/V segmentation models using CSV split files.

### Split files

- Training/validation split CSVs are read from the path passed to `--csv_path_tr`.
- Validation CSV is inferred by replacing `/tr` with `/vl` in that path.
- Example templates are provided in:
  - [tr_av_segmentation_f1.csv](/home/gplaza/OCULAR/data_splits/tr_av_segmentation_f1.csv)
  - [vl_av_segmentation_f1.csv](/home/gplaza/OCULAR/data_splits/vl_av_segmentation_f1.csv)

### Example command

```bash
python train.py \
  --csv_path_tr data_splits/tr_av_segmentation_f1.csv \
  --model_name base_unet_repvgg_b3 \
  --problem_type multi_class \
  --im_size 1024/1024 \
  --batch_size 4 \
  --optimizer nadam \
  --lr 1e-4 \
  --n_epochs 100 \
  --zones junctions/arcades \
  --lambdas 1.0/1.25
```

`--zones` supports `junctions` and `arcades`.

---

## Zone Extraction

This script processes a `data/` folder containing retinal fundus images and associated vessel/optic disc/crossings segmentations to generate **junction and vessel zone masks** used for analysis. For each image:

- **Bifurcations (arteries & veins):**  
  Extracts geometric bifurcation points using the PBVM method (`handle_interpoints`) and produces a binary ROI mask (20px diameter) per vessel type.

- **Major vasculature (arteries & veins):**  
  Computes major vessel regions either via morphological opening relative to the optic disc size (`mode="opening"`) or by selecting the largest connected components (`mode="largest_cc"`). User can also manually input the footprint width (fw), we recommend values between 2-4 and visual inspection of the results.

- **Crossings ROIs:**  
  Generates circular masks (20px diameter) around the centroids of crossing regions detected in the input segmentation.

### Folder Requirements

The following folders must exist inside the root `data/` directory:

- `images/` — RGB fundus images (`.png`)
- `artery/` — binary artery segmentation masks (`.png`)
- `vein/` — binary vein segmentation masks (`.png`)
- `optic_disc/` — optic disc segmentation masks (`.png`)
- `crossings/` — binary crossings segmentation masks (`.png`)

Each file should be named consistently across all folders.

### Example Data Download

[Download example data.zip](https://drive.google.com/file/d/1x01n3sbI_QUy8DxjQ2KSqKypHZpYw8Wy/view?usp=drive_link)

### How to Run

```bash
python extract_zones.py --data_root /path/to/data \
                        --image_type ODC \
                        --fw 3
```

---

## Release of New Artery-Vein Annotations

### Datasets

Artery-vein segmentations extracted with OCULAR and semi-automatically refined using ground-truth binary vessel annotations are available on Hugging Face at [GonzaloPlaaza/OCULAR](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR) for the following open-source datasets (1,542 images). FIVES annotations are being released in stages: 400 of its 800 images are available now. Each dataset folder also contains the FOV masks and a `crop_padding.csv` file, and `preprocess.py` maps the annotations to and from the original images.

| Dataset | N | Center | FOV | Resolution (px) | Region | Pathologies | **A/V Annotations** | Dataset Download |
|--------|---|--------|-----|----------------|--------|-------------|----------------| --------|
| ARIA | 143 | M | 50° | 576x768 | UK | DR, AMD | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/ARIA) | [[Link]](https://www.researchgate.net/post/How_can_I_find_the_ARIA_Automatic_Retinal_Image_Analysis_Dataset) |
| CHASE_DB1 | 28 | D | 30° | 1280x960 | UK | H | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/CHASE_DB1) | [[Link]](https://www.kaggle.com/datasets/rashasarhanalharthi/chase-db1) |
| DR HAGIS | 40 | M | 45° | [1880x2816], [1944x2896], [2136x3216], [2304x3456], [3168x4752] | UK | G, DR, AMD, HR | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/DR_HAGIS) | [[Link]](https://zenodo.org/records/10847157) |
| DRiDB | 50 | M | 45° | 576×720 | CR | DR | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/DRiDB) | [[Link]](https://ipg.fer.hr/ipg/resources/image_database) |
| FIVES | 800 | M | 50° | 2048×2048 | CN | DR, POAG, AMD | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/FIVES) | [[Link]](https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169) |
| FOVEA | 80 | M | 45° | [1080x1920], [1934x1960] | UK | -- | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/FOVEA) | [[Link]](https://github.com/rvimlab/FOVEA) |
| IDRiD | 81 | M | 50° | 2848x4288 | IN | DR | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/IDRiD) | [[Link]](https://www.kaggle.com/datasets/aaryapatel98/indian-diabetic-retinopathy-image-dataset) |
| MESSIDOR-MAPLES-DR | 187 | M | 30° | 1444×1444 | FR | DR, ME | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/MESSIDOR-MAPLES-DR) | [[Link]](https://github.com/LIV4D/MAPLES-DR) |
| ORVS | 49 | D | 30° | 1444×1444 | CAN | -- | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/ORVS) | [[Link]](https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/ORVS.md) |
| STARE | 18 | M | 35° | 605×700 | US | POAG | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/STARE) | [[Link]](https://cecas.clemson.edu/~ahoover/stare/) |
| TREND | 34 | M | 45° | 2560×1960 | BE | G | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/TREND) | [[Link]](https://zenodo.org/records/4521044) |
| VEVIO | 32 | M | 30° | 640x480 + mosaics | US | -- | [Link](https://huggingface.co/datasets/GonzaloPlaaza/OCULAR/tree/main/VEVIO)  | [[Link]](https://people.duke.edu/~sf59/Estrada_BOE_2012.htm) |

### Semi-Automatic Refinement Procedure

A/V annotation correction consisted in the following steps:

1) 4-class (background, B; artery, A; vein, V; crossing; C) probability map extraction in 1024x1024 resolution using OCULAR-Net.
2) Bicubic resizing plus Li threshold of corresponding ground-truth (GT) binary vessel maps to 1024x1024 resolution. Since we train at 1024x1024, we must refine at that resolution to encourage the best possible ground-truth quality.
3) Removal of FP using the GT vessel mask.
4) Addition of missing vessels (FNs) using the probability maps. At a FP pixel, where the model predicted B, we know $\textit{via}$ the GT maps that a vessel exists. Therefore, we momentarily assign the next most probable class, and annotate it using the following "soft" color palette:

```
class_to_color = {
1: [238, 130, 238], #violet for arteries
2: [135, 206, 235],  #sky blue for veins
3: [180, 180, 0]     #dark yellow for crossings
}
```

5) Finally, pixels which were assigned a vessel class and fall inside the vessel GT, are kept as the model predicted. This 5-step process generates a 7-color segmentation map ready for manual refinement.
6) Using our own-built app, `annotation_tool.html`, we correct errors by "painting" on top of the pre-refined segmentation. Our app allows for the 3 canonical vessel classes and further allows an $\textit{uncertain}$ class in ambiguous situations. If a pixel is annotated as class $x$, it will be assigned that class in the final refined segmentation. Otherwise, if it was a TP it maintains its class; if it was a FN, it is assigned the corresponding hard label (i.e., from violet to red in arteries). Our tool saves the manual annotations as .png files. Resulting segmentations are multiplied with the GT vessel mask to eliminate FPs from the annotation process. 

![Vessel Refinement Tool](figures/vessel_refinement.png)

*Figure 2. Vessel refinement tool screenshot with zoomed-in failure modes from a FIVES sample. Our tool allows the selection of brush class (color) & size, independent zoom for each view (segmentation, left; original fundus image, right) and annotation export in .zip files. The three failure modes are: (top left) artery bifurcates into a vein, i.e., label swap across a segment; (middle) missed a/v crossing; (bottom right) small independent vessel for which a label cannot be confidently assigned, i.e. uncertain.*

### Usage

**(1) Pre-refine single sample**

```bash
python vessel_refinement.py prerefine \
  --prob path/to/prob.npy \
  --vessel path/to/vessel.png \
  --out output.png
```

After refining with our annotation tool:

**(2) Final segmentation extraction**

```bash
python vessel_refinement.py refine \
  --prerefined path/to/prerefined.png \
  --annotation path/to/annotation.png \
  --vessel path/to/vessel.png \
  --out final.png
```

---

## Acknowledgements

OCULAR is built on publicly available retinal datasets and open-source tools. We thank their authors for making them available. If you use OCULAR, please also cite the original works of the datasets and tools you use, and check the license of each dataset on its original page before redistributing or reusing it.

### Datasets

- **Training:** AVRDB [[1]](https://doi.org/10.1016/j.artmed.2018.06.004), DRIVE [[2]](https://doi.org/10.1109/TMI.2004.825627)[[3]](https://doi.org/10.1007/978-3-642-40763-5_54), ENRICH [[4]](https://arxiv.org/abs/2503.01190), FIVES-AV [[5]](https://doi.org/10.1038/s41597-022-01564-3), Fundus-AVSeg [[6]](https://doi.org/10.1038/s41597-025-05381-2), GAVE [[7]](https://doi.org/10.5281/zenodo.15081506), GRAPE [[8]](https://doi.org/10.1038/s41597-023-02424-4), HRF [[9]](https://doi.org/10.1155/2013/154860), INSPIRE [[10]](https://doi.org/10.1109/TMI.2011.2159619), LES-AV [[11]](https://doi.org/10.1007/978-3-030-00934-2_8), Leuven-Haifa [[12]](https://doi.org/10.1038/s41597-024-03086-6)[[13]](https://doi.org/10.1088/1361-6579/ad3d28), MAGREBHIA [[14]](https://doi.org/10.1117/12.2293584), MESSIDOR-AV [[15]](https://doi.org/10.5566/ias.1155), PAPILA [[16]](https://doi.org/10.1038/s41597-022-01388-1)
- **In-distribution test:** DualModal [[17]](https://doi.org/10.1109/ACCESS.2019.2914319)[[18]](https://doi.org/10.21227/wbpy-mf57), UNAF [[13]](https://doi.org/10.1088/1361-6579/ad3d28)
- **Out-of-distribution test:** AV-WIDE [[19]](https://doi.org/10.1109/TMI.2015.2443117), IOSTAR-AV [[20]](https://doi.org/10.1109/TMI.2016.2587062)[[21]](https://doi.org/10.1007/978-3-319-20801-5_35), MBRSET [[22]](https://doi.org/10.1038/s41597-025-04627-3), RAVIR [[23]](https://doi.org/10.1109/JBHI.2022.3163352), TREND-AV [[24]](https://doi.org/10.1371/journal.pone.0254918)
- **New A/V annotations:** ARIA [[25]](https://doi.org/10.1016/j.jfranklin.2008.04.009), CHASE_DB1 [[26]](https://doi.org/10.1109/TBME.2012.2205687), DR HAGIS [[27]](https://doi.org/10.1117/1.JMI.4.1.014503), DRiDB [[28]](https://doi.org/10.1109/ISPA.2013.6703830), FIVES [[5]](https://doi.org/10.1038/s41597-022-01564-3), FOVEA [[29]](https://doi.org/10.1038/s41597-025-04965-2), IDRiD [[30]](https://doi.org/10.3390/data3030025), MESSIDOR-MAPLES-DR [[15]](https://doi.org/10.5566/ias.1155)[[31]](https://doi.org/10.1038/s41597-024-03739-6), ORVS [[32]](https://doi.org/10.1109/ICPR48806.2021.9412378), STARE [[33]](https://doi.org/10.1109/42.845178), TREND [[24]](https://doi.org/10.1371/journal.pone.0254918), VEVIO [[34]](https://doi.org/10.1364/BOE.2.002871)
- **UNAF**: introduced in the LUNet paper [[13]](https://doi.org/10.1088/1361-6579/ad3d28) and now distributed with [PVBM](https://pvbm.readthedocs.io/en/latest/index.html#artery-veins-blood-vessel-segmentation-datasets) under the MIT license.
- **REYIA**: available on [Hugging Face](https://huggingface.co/datasets/JonathanFhima/REYIA). Please cite [[4]](https://arxiv.org/abs/2503.01190). REYIA includes the following datasets used in OCULAR: AV-WIDE, ENRICH, FIVES-AV, GRAPE, MAGREBHIA, MBRSET, MESSIDOR-AV, PAPILA and TREND-AV.
- **MESSIDOR** (used in MESSIDOR-AV and MESSIDOR-MAPLES-DR): Kindly provided by the Messidor program partners (see https://www.adcis.net/en/third-party/messidor/).

Leuven-Haifa and REYIA bring together images released under several licenses. Please check the license of each subset on the dataset pages before redistributing or reusing them.

### Code

- **PVBM** (Python Vasculature Biomarker toolbox, MIT license): `utils/DiscSegmenter.py` and `utils/GeometricalVBMs.py` contain code adapted from PVBM. Please cite the toolbox ([documentation](https://pvbm.readthedocs.io/en/latest/)) and its paper [[35]](https://doi.org/10.1007/978-3-031-25066-8_15).

### References

1. Akbar S, Akram MU, Sharif M, Tariq A, Khan SA. Decision support system for detection of hypertensive retinopathy using arteriovenous ratio. *Artificial Intelligence in Medicine* 90:15–24, 2018. [doi:10.1016/j.artmed.2018.06.004](https://doi.org/10.1016/j.artmed.2018.06.004)
2. Staal J, Abramoff MD, Niemeijer M, Viergever MA, van Ginneken B. Ridge-Based Vessel Segmentation in Color Images of the Retina. *IEEE Transactions on Medical Imaging* 23(4):501–509, 2004. [doi:10.1109/TMI.2004.825627](https://doi.org/10.1109/TMI.2004.825627)
3. Hu Q, Abràmoff MD, Garvin MK. Automated Separation of Binary Overlapping Trees in Low-Contrast Color Retinal Images. *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2013*, pp. 436–443, 2013. [doi:10.1007/978-3-642-40763-5_54](https://doi.org/10.1007/978-3-642-40763-5_54)
4. Fhima J, Van Eijgen J, Beeckmans L, Jacobs T, Freiman M, Nakayama LF, et al. Enhancing Retinal Vessel Segmentation Generalization via Layout-Aware Generative Modelling. *arXiv:2503.01190*, 2025. [doi:10.48550/arXiv.2503.01190](https://doi.org/10.48550/arXiv.2503.01190)
5. Jin K, Huang X, Zhou J, Li Y, Yan Y, Sun Y, et al. FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation. *Scientific Data* 9(1), 2022. [doi:10.1038/s41597-022-01564-3](https://doi.org/10.1038/s41597-022-01564-3)
6. Deng Z, Gao W, Gong Z, Gan R, Chen L, Zhang S, et al. A Fundus Image Dataset for AI-based Artery-Vein Vessel Segmentation. *Scientific Data* 12(1), 2025. [doi:10.1038/s41597-025-05381-2](https://doi.org/10.1038/s41597-025-05381-2)
7. Fang H, Xu Y, Yang W, Bogunović H, Fu H. Generalized Analysis of Vessels in Eye (GAVE) Challenge 2025. *Zenodo*, 2025. [doi:10.5281/zenodo.15081506](https://doi.org/10.5281/zenodo.15081506)
8. Huang X, Kong X, Shen Z, Ouyang J, Li Y, Jin K, et al. GRAPE: A multi-modal dataset of longitudinal follow-up visual field and fundus images for glaucoma management. *Scientific Data* 10(1), 2023. [doi:10.1038/s41597-023-02424-4](https://doi.org/10.1038/s41597-023-02424-4)
9. Budai A, Bock R, Maier A, Hornegger J, Michelson G. Robust Vessel Segmentation in Fundus Images. *International Journal of Biomedical Imaging* 2013:1–11, 2013. [doi:10.1155/2013/154860](https://doi.org/10.1155/2013/154860)
10. Niemeijer M, Xu X, Dumitrescu AV, Gupta P, van Ginneken B, Folk JC, et al. Automated Measurement of the Arteriolar-to-Venular Width Ratio in Digital Color Fundus Photographs. *IEEE Transactions on Medical Imaging* 30(11):1941–1950, 2011. [doi:10.1109/TMI.2011.2159619](https://doi.org/10.1109/TMI.2011.2159619)
11. Orlando JI, Barbosa Breda J, van Keer K, Blaschko MB, Blanco PJ, Bulant CA. Towards a Glaucoma Risk Index Based on Simulated Hemodynamics from Fundus Images. *Medical Image Computing and Computer Assisted Intervention – MICCAI 2018*, pp. 65–73, 2018. [doi:10.1007/978-3-030-00934-2_8](https://doi.org/10.1007/978-3-030-00934-2_8)
12. Van Eijgen J, Fhima J, Billen Moulin-Romsée M-I, Behar JA, Christinaki E, Stalmans I. Leuven-Haifa High-Resolution Fundus Image Dataset for Retinal Blood Vessel Segmentation and Glaucoma Diagnosis. *Scientific Data* 11(1), 2024. [doi:10.1038/s41597-024-03086-6](https://doi.org/10.1038/s41597-024-03086-6)
13. Fhima J, Van Eijgen J, Billen Moulin-Romsée M-I, Brackenier H, Kulenovic H, Debeuf V, et al. LUNet: deep learning for the segmentation of arterioles and venules in high resolution fundus images. *Physiological Measurement* 45(5):055002, 2024. [doi:10.1088/1361-6579/ad3d28](https://doi.org/10.1088/1361-6579/ad3d28)
14. Almazroa AA, Alodhayb S, Osman E, Ramadan E, Hummadi M, Dlaim M, et al. Retinal fundus images for glaucoma analysis: the RIGA dataset. *Medical Imaging 2018: Imaging Informatics for Healthcare, Research, and Applications*, pp. 8, 2018. [doi:10.1117/12.2293584](https://doi.org/10.1117/12.2293584)
15. Decencière E, Zhang X, Cazuguel G, Lay B, Cochener B, Trone C, et al. Feedback on a Publicly Distributed Image Database: The Messidor Database. *Image Analysis & Stereology* 33(3):231–234, 2014. [doi:10.5566/ias.1155](https://doi.org/10.5566/ias.1155)
16. Kovalyk O, Morales-Sánchez J, Verdú-Monedero R, Sellés-Navarro I, Palazón-Cabanes A, Sancho-Gómez J-L. PAPILA: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment. *Scientific Data* 9(1), 2022. [doi:10.1038/s41597-022-01388-1](https://doi.org/10.1038/s41597-022-01388-1)
17. Zhang S, Zheng R, Luo Y, Wang X, Mao J, Roberts CJ, et al. Simultaneous Arteriole and Venule Segmentation of Dual-Modal Fundus Images Using a Multi-Task Cascade Network. *IEEE Access* 7:57561–57573, 2019. [doi:10.1109/ACCESS.2019.2914319](https://doi.org/10.1109/ACCESS.2019.2914319)
18. Zhang S, Sun M. DualModal2019. *IEEE DataPort*, 2019. [doi:10.21227/wbpy-mf57](https://doi.org/10.21227/wbpy-mf57)
19. Estrada R, Allingham MJ, Mettu PS, Cousins SW, Tomasi C, Farsiu S. Retinal Artery-Vein Classification via Topology Estimation. *IEEE Transactions on Medical Imaging* 34(12):2518–2534, 2015. [doi:10.1109/TMI.2015.2443117](https://doi.org/10.1109/TMI.2015.2443117)
20. Zhang J, Dashtbozorg B, Bekkers E, Pluim JPW, Duits R, ter Haar Romeny BM. Robust Retinal Vessel Segmentation via Locally Adaptive Derivative Frames in Orientation Scores. *IEEE Transactions on Medical Imaging* 35(12):2631–2644, 2016. [doi:10.1109/TMI.2016.2587062](https://doi.org/10.1109/TMI.2016.2587062)
21. Abbasi-Sureshjani S, Smit-Ockeloen I, Zhang J, Ter Haar Romeny B. Biologically-Inspired Supervised Vasculature Segmentation in SLO Retinal Fundus Images. *Image Analysis and Recognition*, pp. 325–334, 2015. [doi:10.1007/978-3-319-20801-5_35](https://doi.org/10.1007/978-3-319-20801-5_35)
22. Wu C, Restrepo D, Nakayama LF, Zago Ribeiro L, Shuai Z, Barboza NS, et al. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. *Scientific Data* 12(1), 2025. [doi:10.1038/s41597-025-04627-3](https://doi.org/10.1038/s41597-025-04627-3)
23. Hatamizadeh A, Hosseini H, Patel N, Choi J, Pole CC, Hoeferlin CM, et al. RAVIR: A Dataset and Methodology for the Semantic Segmentation and Quantitative Analysis of Retinal Arteries and Veins in Infrared Reflectance Imaging. *IEEE Journal of Biomedical and Health Informatics* 26(7):3272–3283, 2022. [doi:10.1109/JBHI.2022.3163352](https://doi.org/10.1109/JBHI.2022.3163352)
24. Popovic N, Vujosevic S, Radunović M, Radunović M, Popovic T. TREND database: Retinal images of healthy young subjects visualized by a portable digital non-mydriatic fundus camera. *PLOS ONE* 16(7):e0254918, 2021. [doi:10.1371/journal.pone.0254918](https://doi.org/10.1371/journal.pone.0254918)
25. Farnell DJJ, Hatfield FN, Knox P, Reakes M, Spencer S, Parry D, et al. Enhancement of blood vessels in digital fundus photographs via the application of multiscale line operators. *Journal of the Franklin Institute* 345(7):748–765, 2008. [doi:10.1016/j.jfranklin.2008.04.009](https://doi.org/10.1016/j.jfranklin.2008.04.009)
26. Fraz MM, Remagnino P, Hoppe A, Uyyanonvara B, Rudnicka AR, Owen CG, et al. An Ensemble Classification-Based Approach Applied to Retinal Blood Vessel Segmentation. *IEEE Transactions on Biomedical Engineering* 59(9):2538–2548, 2012. [doi:10.1109/TBME.2012.2205687](https://doi.org/10.1109/TBME.2012.2205687)
27. Holm S, Russell G, Nourrit V, McLoughlin N. DR HAGIS—a fundus image database for the automatic extraction of retinal surface vessels from diabetic patients. *Journal of Medical Imaging* 4(01):1–11, 2017. [doi:10.1117/1.JMI.4.1.014503](https://doi.org/10.1117/1.JMI.4.1.014503)
28. Prentasic P, Loncaric S, Vatavuk Z, Bencic G, Subasic M, Petkovic T, et al. Diabetic retinopathy image database(DRiDB): A new database for diabetic retinopathy screening programs research. *2013 8th International Symposium on Image and Signal Processing and Analysis (ISPA)*, pp. 711–716, 2013. [doi:10.1109/ISPA.2013.6703830](https://doi.org/10.1109/ISPA.2013.6703830)
29. Ravasio CS, Flores-Sánchez B, Bloch E, Bergeles C, da Cruz L. FOVEA: Preoperative and intraoperative retinal fundus images with optic disc and retinal vessel annotations. *Scientific Data* 12(1), 2025. [doi:10.1038/s41597-025-04965-2](https://doi.org/10.1038/s41597-025-04965-2)
30. Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, et al. Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research. *Data* 3(3):25, 2018. [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025)
31. Lepetit-Aimon G, Playout C, Boucher MC, Duval R, Brent MH, Cheriet F. MAPLES-DR: MESSIDOR Anatomical and Pathological Labels for Explainable Screening of Diabetic Retinopathy. *Scientific Data* 11(1), 2024. [doi:10.1038/s41597-024-03739-6](https://doi.org/10.1038/s41597-024-03739-6)
32. Sarhan A, Rokne J, Alhajj R, Crichton A. Transfer Learning Through Weighted Loss Function and Group Normalization for Vessel Segmentation from Retinal Images. *2020 25th International Conference on Pattern Recognition (ICPR)*, pp. 9211–9218, 2021. [doi:10.1109/ICPR48806.2021.9412378](https://doi.org/10.1109/ICPR48806.2021.9412378)
33. Hoover AD, Kouznetsova V, Goldbaum M. Locating blood vessels in retinal images by piecewise threshold probing of a matched filter response. *IEEE Transactions on Medical Imaging* 19(3):203–210, 2000. [doi:10.1109/42.845178](https://doi.org/10.1109/42.845178)
34. Estrada R, Tomasi C, Cabrera MT, Wallace DK, Freedman SF, Farsiu S. Enhanced video indirect ophthalmoscopy (VIO) via robust mosaicing. *Biomedical Optics Express* 2(10):2871, 2011. [doi:10.1364/BOE.2.002871](https://doi.org/10.1364/BOE.2.002871)
35. Fhima J, Van Eijgen J, Stalmans I, Men Y, Freiman M, Behar JA. PVBM: A Python Vasculature Biomarker Toolbox Based on Retinal Blood Vessel Segmentation. *Computer Vision – ECCV 2022 Workshops*, pp. 296–312, 2023. [doi:10.1007/978-3-031-25066-8_15](https://doi.org/10.1007/978-3-031-25066-8_15)

BibTeX for all references: [references.bib](references.bib).


---

## Citation

If you use OCULAR or OCULAR-Net in your work, please cite our [paper](https://papers.miccai.org/miccai-2026-sat/paper/OMIA_030.pdf):

```bibtex
@InProceedings{PlaGon_Beyond_MICCAISAT2026,
        author = { Plaza, Gonzalo AND Sanchez, Maria AND Serra-Castanera, Alicia AND Valls-Esteve, Arnau AND Mata Miquel, Christian AND Camara, Oscar AND Galdran, Adrian},
        title = { { Beyond Dice: Clinically Meaningful Large-Scale Retinal Artery/Vein Segmentation } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 17270},
        month = {pending},
        page = {pending}
}
```

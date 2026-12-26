# Industrial Defect Detection

This project checks photos of metal nuts, decides whether to accept or reject each part, and shows where the defect is. It learns from photos of good parts only, because factories usually have many good parts and few defective ones.

![Five parts with the decision and the score map](figures/inspection.png)

*Top: the photo and the decision. Bottom: the score map, where bright areas look different from good parts.*

## Results

Tested on 115 photos: 93 defective parts and 22 good parts.

| | Result |
|---|---|
| Defective parts rejected | 91 of 93 |
| Good parts accepted | 21 of 22 |
| Brightest point inside the true defect | 89 of 93 |
| Time per part, CPU with 2 cores (ONNX) | 258 ms |
| Time per part, T4 GPU (PyTorch) | 36 ms |

The limit between accept and reject was set with 22 good parts that were kept aside. The test photos were not used to choose it.

![Scores of all parts and the limit](figures/scores_and_limit.png)

## Two methods compared

| Method | Image AUROC | Pixel AUROC |
|---|---|---|
| Autoencoder | 0.493 | 0.699 |
| **Feature comparison (simplified PatchCore)** | **0.995** | **0.980** |

AUROC is 0.5 for guessing and 1.0 for a perfect result. Image AUROC measures whether defective parts score higher than good parts. Pixel AUROC measures whether the score map points to the right place.

The autoencoder redraws the photo and looks for differences. It did no better than guessing, probably because it also marked shiny metal that is normal. Feature comparison describes small regions with a ResNet-18 trained on ImageNet and measures how far each region is from the regions of good parts. I chose this method for the accept or reject decision.

## What I learned

- **Accuracy can mislead.** A model that always answers "defective" would reach 81% accuracy on this test set.
- **What looks hard to me is not always hard for the model.** I expected scratches to be the hardest defect. By AUROC, color defects were slightly harder.
- **The two missed defects look almost like normal metal.** Finding both would need a lower limit that also rejects more than a third of the good parts. Parts with a score close to the limit should be checked by a person.

## Notebooks

| Notebook | Content | |
|---|---|---|
| [01_explore_data](notebooks/01_explore_data.ipynb) | Photos, defect types and defect sizes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prayoga01/industrial-defect-detection/blob/main/notebooks/01_explore_data.ipynb) |
| [02_detect_defects](notebooks/02_detect_defects.ipynb) | Two methods and their comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prayoga01/industrial-defect-detection/blob/main/notebooks/02_detect_defects.ipynb) |
| [03_accept_or_reject](notebooks/03_accept_or_reject.ipynb) | The limit, the mistakes and the location of defects | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prayoga01/industrial-defect-detection/blob/main/notebooks/03_accept_or_reject.ipynb) |
| [04_speed](notebooks/04_speed.ipynb) | ONNX export and time per part | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prayoga01/industrial-defect-detection/blob/main/notebooks/04_speed.ipynb) |

Run them in order in Google Colab. Notebooks 2 and 4 use a T4 GPU. The results are passed on through your Google Drive, in the folder `industrial-defect-detection`.

**Tools:** Python, PyTorch, OpenCV, scikit-learn, ONNX Runtime, FastAPI, Docker

## API

The model also runs as an API, built with FastAPI and Docker.

```
docker build -t defect-detection .
docker run --rm -p 8000:8000 defect-detection
```

Open http://127.0.0.1:8000/docs and upload a photo to `POST /inspect`. The `samples` folder has two photos to try. The API returns the decision, the score and the limit:

```json
{"decision": "REJECT", "score": 2.226, "limit": 2.016}
```

For both sample photos, the API gives the same decision and score as the notebooks.

## Limitations

- Only one product, the metal nut, was tested.
- The limit depends on one good part with the highest score. A factory should use many more good parts to set it.
- All photos come from the same dataset. Other lighting or cameras were not tested.
- The times were measured on shared Colab machines and do not include taking the photo.

## Data and references

The photos come from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use only). The figures in this repository contain photos from the dataset, with outlines, labels and score maps added, and are shared under the same license. The model file stores features of the training photos, and `samples` contains two photos from the dataset, so both are shared under the same license.

- Bergmann, P., Fauser, M., Sattlegger, D., and Steger, C. "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." CVPR 2019.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., and Gehler, P. "Towards Total Recall in Industrial Anomaly Detection." CVPR 2022.

## Author

I Made Dharma Yoga Pratama
[LinkedIn](https://www.linkedin.com/in/dharma-yoga) | [GitHub](https://github.com/prayoga01)

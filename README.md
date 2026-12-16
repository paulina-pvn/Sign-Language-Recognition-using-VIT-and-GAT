# 🤟 Sign Language Recognition using Vision Transformer (ViT) and Graph Attention Networks (GAT)

## 📌 About

This project presents a hybrid deep learning framework for **Sign Language Recognition (SLR)** using video sequences. The system integrates **Vision Transformers (ViT)** for capturing global visual dependencies and **Graph Attention Networks (GAT)** for modeling spatial relationships between hand keypoints.

The model combines visual and structural information to improve gesture understanding and achieve high classification accuracy.

---

## 🧭 System Architecture  

<p align="center">
  <img src="https://github.com/user-attachments/assets/112bb6c2-8ba6-470f-b9a4-402108776781" width="500"/>
</p>

<p align="center"><i>Hybrid ViT + GAT architecture for sign language recognition</i></p>

---

## ✨ Key Features

- 🎥 Automated frame extraction from video sequences  
- ✋ Hand keypoint detection using MediaPipe  
- 🧠 Vision Transformer (ViT) for global feature learning  
- 🔗 Graph Attention Network (GAT) for spatial modeling  
- ⚡ Feature fusion for improved classification accuracy  
- 📊 Interactive Streamlit interface for real-time predictions  

---

## 📂 Dataset

- **Dataset Used:** WLASL (Word-Level American Sign Language)  
- Large-scale dataset containing labeled sign language video samples  
- 🔗 https://github.com/dxli94/WLASL  

---

## 📊 Results

The proposed hybrid model demonstrates significant improvement over standalone architectures.

### 🔹 Model Comparison

| Model                          | Accuracy (%) |
|--------------------------------|-------------|
| CNN Baseline                   | 68          |
| LSTM (Temporal Model)          | 72          |
| Vision Transformer (ViT)       | 82          |
| Graph Attention Network (GAT)  | 79          |
| **Proposed ViT + GAT (Ours)**  | **94.7**    |

---

### 🔹 Performance Metrics

| Metric     | Value  |
|------------|--------|
| Accuracy   | 94.7%  |
| Precision  | 93%    |
| Recall     | 92%    |
| F1 Score   | 92.5%  |

---

## 📊 Training Performance

<p align="center">
  <img width="1042" height="572" alt="accuracy curve slr" src="https://github.com/user-attachments/assets/8dc37b5d-e172-42c5-86de-7317c7d73d06" />
</p>

<p align="center"><i>Training accuracy curve showing convergence</i></p>

---

## 📊 Confusion Matrix

<p align="center">
  <img width="1018" height="803" alt="confusion_matrix_slr" src="https://github.com/user-attachments/assets/155a820f-e5f2-458a-8727-0385dae22531" />
</p>

<p align="center"><i>Confusion matrix showing classification performance</i></p>

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/Sign-Language-Recognition.git
cd Sign-Language-Recognition

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```
---
## ▶️ How to Run
🔹 1. Extract Frames
```bash
python preprocessing/extract_frames.py
```
🔹 2. Extract Keypoints
```bash
python preprocessing/extract_keypoints.py
```
🔹 3. Cache Frames
```bash
python preprocessing/cache_frames.py
```
🔹 4. Create a held-out split and train
```bash
python -m training.create_split --frame-dir dataset/WLASL/frame_cache --output dataset/WLASL/split.json
python -m training.train --split-manifest dataset/WLASL/split.json
```
🔹 5. Run Application
```bash
streamlit run demo/streamlit_app.py
Live Camera prediction:
python -m inference.predict_live
```
---

## Reproducing WLASL training and adapting to LSF

The video files and WLASL metadata are not included in this repository. Read and accept the WLASL data agreement before downloading. Place `WLASL_v0.3.json` in `dataset/WLASL/`, then inspect the planned subset before downloading. These steps use the 20 most frequent glosses as a manageable WLASL pilot (not a full WLASL100 reproduction).

```bash
python preprocessing/download_wlasl_subset.py --plan-only
python preprocessing/download_wlasl_subset.py --num-classes 20
python preprocessing/trim_wlasl_subset.py --num-classes 20 --output-dir dataset/WLASL/wlasl20
python preprocessing/extract_frames.py --video-dir dataset/WLASL/wlasl20 --frame-dir dataset/WLASL/frames20
python preprocessing/extract_keypoints.py --frame-dir dataset/WLASL/frames20 --keypoint-dir dataset/WLASL/keypoints20
python preprocessing/cache_frames.py --frame-dir dataset/WLASL/frames20 --cache-dir dataset/WLASL/frame_cache20
python -m training.create_split --frame-dir dataset/WLASL/frame_cache20 --output dataset/WLASL/wlasl20_split.json
python -m training.train --frame-dir dataset/WLASL/frame_cache20 --keypoint-dir dataset/WLASL/keypoints20 --split-manifest dataset/WLASL/wlasl20_split.json --epochs 25 --learning-rate 1e-4 --backbone-learning-rate 1e-5 --unfreeze-last-vit-blocks 1 --output weights/wlasl20.pth
```

Downloads go to `dataset/WLASL/raw_videos/`. The downloader skips existing files, so it can be rerun to continue after interruptions. Some metadata URLs are dead or blocked; unavailable videos are skipped. The trim step applies WLASL's annotated intervals and saves each clip under its gloss. Frame extraction, keypoint extraction and caching use separate `*20` folders so the earlier WLASL5 smoke-test data cannot leak into this experiment. The split is made by whole video, never by frames. Monitor disk space between stages. Once the clips are trimmed and verified, raw source downloads can be removed to reclaim space; keep the trimmed clips and caches through training/evaluation.

To adapt the learned WLASL feature weights, first preprocess the local DTW video folders into the same `frame_cache/<label>/<video-id>.pt` and `keypoints/<label>/<video-id>.npy` layout. User-uploaded videos are excluded. Then create a separate LSF split manifest and fine-tune:

```bash
python preprocessing/prepare_lsf.py
python -m training.create_split --frame-dir dataset/LSF/frame_cache --output dataset/LSF/split.json
python -m training.train --frame-dir dataset/LSF/frame_cache --keypoint-dir dataset/LSF/keypoints --split-manifest dataset/LSF/split.json --init-checkpoint weights/wlasl20.pth --epochs 25 --learning-rate 1e-5 --backbone-learning-rate 1e-6 --unfreeze-last-vit-blocks 1 --output weights/lsf_model.pth
```

The split tool keeps at least one training clip per class. Classes with only one clip are reported because they cannot have an independent test example. With the current small LSF collection, held-out accuracy will have high uncertainty; add multiple independently recorded clips per sign (and, ideally, different signers) before drawing conclusions.

The WLASL checkpoint initializes compatible ViT/GAT weights; the LSF classifier is newly initialized because its output labels differ. The ViT image backbone starts from ImageNet-pretrained `timm` weights (`pretrained=True`). By default, the final ViT transformer block and final normalization layer are fine-tuned, using a learning rate one tenth that of the other layers. Increase `--unfreeze-last-vit-blocks` only if you have enough data and compute; full-backbone fine-tuning is likely to overfit this small LSF dataset.

### Experimental pose-only Transformer

The repository also includes a lightweight encoder-only Transformer baseline that classifies the existing MediaPipe hand-keypoint sequences without loading RGB frames or using the ViT/GAT branches. It is inspired by the keypoint-Transformer approach in Woods and Rana (2023), but it is **not a reproduction** of that paper: this project currently has one 21-point hand representation per frame, while the paper used WLASL-alt, OpenPose body-and-hand keypoints, and signer-size normalization. Keep the official split and seed fixed when comparing this model with `vit_gat`.

```bash
python -m training.train \
  --architecture pose_transformer \
  --frame-dir dataset/WLASL/frame_cache50 \
  --keypoint-dir dataset/WLASL/keypoints50 \
  --split-manifest dataset/WLASL/wlasl50_official_split.json \
  --epochs 25 \
  --early-stopping-patience 5 \
  --seed 42 \
  --optimizer adamw \
  --weight-decay 1e-4 \
  --output weights/wlasl50_pose_transformer_seed42.pth
```

This command uses the existing frame and keypoint caches; the pose-only model skips loading frame tensors during training. Training logs include top-1 accuracy and macro-F1 for training and validation. The plotting command also writes a macro-F1 graph when these columns are present:

```bash
python training/plot_training_metrics.py evaluation_results/training/wlasl50_pose_transformer_seed42_metrics.csv
```

For LSF fine-tuning, use a pose-Transformer WLASL checkpoint and the same `--architecture pose_transformer` option with the LSF cache and split. A ViT+GAT checkpoint cannot initialize this different architecture. Do not compare the published accuracy directly with this experiment unless the dataset version, keypoint representation, class count, and split protocol match.

---

## 📦 Project Structure
```bash
Sign-Language-Recognition/
│
├── preprocessing/
├── models/
├── training/
├── inference/
├── dataset/
└── streamlit/
```
---
## ✔️ Highlights
- Hybrid architecture combining Transformer + Graph Neural Network
- Captures both global visual features and local spatial relationships
- End-to-end pipeline from raw video → prediction
- Achieves 94.7% accuracy, outperforming traditional models
- Designed for real-time and scalable applications  
---

## 📈 Future Work
- Real-time webcam-based recognition
- Scaling to WLASL2000 dataset
- Temporal attention / sequence transformers
- Mobile/web deployment
- Edge optimization for low-latency inference
---

## Body-and-hands keypoint experiment

An additional MediaPipe extraction adapts the 2023 paper's body-and-hands input to WLASL50: 15 upper-body/face pose landmarks plus 21 landmarks for each hand (57 points, x/y). It applies a per-video normalization inspired by the paper (mean shoulder width, shoulder-to-nose vertical scale, and nose origin). The body landmark mapping and detector differ from OpenPose, so this is an adaptation, not a replication. It uses the official split and existing frame cache only to match video IDs; the pose model skips loading RGB tensors during training.

```bash
python preprocessing/extract_body_hand_keypoints.py \
  --video-dir dataset/WLASL/wlasl50 \
  --output-dir dataset/WLASL/keypoints_bodyhands50 \
  --pose-model ../Medisign-Assist/models/mediapipe/pose_landmarker_lite.task \
  --frames-per-video 8
python -m training.train \
  --architecture pose_transformer_bodyhands \
  --frame-dir dataset/WLASL/frame_cache50 \
  --keypoint-dir dataset/WLASL/keypoints_bodyhands50 \
  --split-manifest dataset/WLASL/wlasl50_official_split.json \
  --epochs 25 --early-stopping-patience 5 --seed 42 \\
  --output weights/wlasl50_bodyhands_transformer_seed42.pth
```

This body-and-hands experiment reached 59.9% validation accuracy and 59.5% untouched test accuracy (66/111 clips), compared with 44.2% validation / 44.1% test for the hand-only Transformer and 36.6% / 39.6% for ViT+GAT. These are results on the project's original WLASL subset and split, not a direct replication of the paper's WLASL-alt/OpenPose experiment.

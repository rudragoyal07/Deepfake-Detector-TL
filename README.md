# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Sample frames and crop faces

From the repository root, download the full-range MediaPipe BlazeFace detector once. The model runs locally on the CPU.

```powershell
curl.exe -fL --create-dirs -o data/models/blaze_face_full_range.tflite https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/main/blaze_face_full_range.tflite
```

With the project environment active, replace the example paths with your own. Use new output folders for each run.

```powershell
python sample_frames.py "C:\clips\example.mp4" "C:\clips\frames"
python crop_faces.py "C:\clips\frames" "C:\clips\faces"
```

OpenCV samples one frame per second. MediaPipe finds faces within each sampled frame, and OpenCV saves the crops. Match each crop's timestamp to the original frame to check for obstructions or missed faces. A frame with zero detections produces zero crops. [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/python)

| Local clip | Sampled frames | Saved crops | Visually usable crops |
| --- | ---: | ---: | ---: |
| First | 7 | 8 | 7 |
| Second | 17 | 11 | 11 |

An arm obscured one crop in the first clip. In the second clip, the detector skipped a partially visible face at the bottom edge around 15 seconds. The usable-crop counts describe the saved images in these two clips.

For the Week 1 learning exercise, open `week1_foundations.ipynb` in Google Colab with **File → Upload notebook** and select **Runtime → Run all**. The notebook uses a generated image to explore PyTorch tensors, a CNN edge filter and Vision Transformer patches. The default CPU runtime is sufficient. [Week 1 notebook](week1_foundations.ipynb) · [Google Colab](https://colab.research.google.com/)

### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video

## Proposed approach

I will start by sampling video frames and cropping the faces I find. I will use a pretrained classifier to score each face crop as an individual image. This will give me an image baseline. For short videos, I will later combine the frame scores into one prediction per clip. I will compare the image and video predictions with labels on real and manipulated samples to see which cases the detector gets wrong.

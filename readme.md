# HappyFace — Smile Detection in Videos

A Deep Learning course project that detects faces in video files or a webcam feed and classifies each detected face as **Smile** or **No smile**. The project uses PyTorch CNNs trained from scratch on GENKI-4K, OpenCV face detection, and a Tkinter desktop interface.

Four experiments compare a small CNN, a deeper CNN, additional lower-face features, and eye-based face alignment. The face-and-mouth model achieved **91.35% test accuracy** on 578 held-out face crops in the recorded experiment.

## Features

- Open a video file or use the default webcam.
- Detect and classify multiple faces in the same frame.
- Display a bounding box, predicted label, and model score for each detected face.
- Play, pause, restart, stop, and seek through a video in the desktop interface.
- Switch models while paused to compare predictions on the same frame.
- Inspect training curves, confusion matrices, classification metrics, and misclassified examples.

## Installation

Use Python 3.10 or later with Tkinter available. The recorded experiments ran with CPU-only PyTorch; the code selects CUDA automatically when available.

Run the following commands from the repository root. A virtual environment is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

The project dependencies include PyTorch, NumPy, OpenCV, scikit-learn, Matplotlib, and Pillow. Tkinter is included in standard Windows Python installations; other installations may require their distribution's Tkinter package.

## Desktop Application

On Windows, double-click `Start_HappyFace.bat` after installing the dependencies. The launcher checks the local `.venv` first, then an Anaconda installation, then Python launchers on `PATH`.

| Control | Action |
| --- | --- |
| **Open Video…** | Select a video and preview its first frame. |
| **Webcam** | Open the default camera. |
| **Group Demo** | Load the included multi-person clip. |
| **Portrait Demo** | Load the included portrait clip. |
| **Model** | Select one of the four trained model variants. |
| **Play / Pause** | Start playback or pause on the current frame. |
| **Timeline** | Seek to another frame in a video file. |
| **Restart** | Return to the beginning of the video. |
| **Stop** | Release the video source or camera. |
| **Current Frame** | Show the number of detected faces and predicted smile/non-smile labels in the current frame. |

Video preview is silent. The percentage shown above a face is the model's softmax score for its predicted class. It can be high even when the prediction is wrong.

## Command-Line Inference

Run these commands from the repository root using the Python environment where the dependencies are installed.

```bash
# Process the included group video with the original CNN
python video.py --input demo/dublin.mp4

# Use the default webcam
python video.py --camera 0

# Run the face-and-mouth model
python video.py --model mouth --input demo/dublin.mp4

# Run the model trained with eye-based alignment
python video.py --model aligned --input demo/dublin.mp4

# Save annotated frames without opening a preview window
python video.py --model aligned --input demo/dublin.mp4 --output results/aligned_demo.mp4 --no-display
```

In the OpenCV preview, press **Space** to pause/resume and **Q** or **Esc** to exit. Exported MP4 files contain annotated video frames without audio. Use `--weights` to supply a checkpoint matching the selected architecture.

The default model loads `results/smile_cnn.pt`. Other variants load `results/experiments/<model>/smile_cnn.pt`.

## Dataset and Preprocessing

GENKI-4K contains 4,000 images with expression labels: `1` for smile and `0` for non-smile. The original class counts are 2,162 smile and 1,838 non-smile images. Label row N is matched to image `fileNNNN.jpg` by its numeric ID.

The preprocessing pipeline reads grayscale images, detects faces with OpenCV's frontal-face Haar cascade, keeps the largest detected face in each dataset image, adds a 12% margin, and resizes the crop to **48 × 48**. Pixel values are scaled to **[0, 1]** before classification.

Face detection retained **3,847 images**. It failed on 153 images: 78 smile and 75 non-smile examples. The reported classification metrics apply to the retained face crops.

If the dataset archive is missing, download the legacy **GENKI-4K** archive from the [official MPLab dataset page](https://mplab.ucsd.edu/398/) and save it as `data/genki4k.tar`. The preparation script reads the archive directly.

```bash
# Prepare ordinary face crops
python prepare_data.py

# Prepare aligned crops, with ordinary crops as fallback
python prepare_data.py --align
```

The generated files are `data/genki_faces.npz` and `data/genki_faces_aligned.npz`.

## Models

| CLI name | Architecture | Parameters |
| --- | --- | ---: |
| `baseline` | Three Conv–BatchNorm–ReLU–MaxPool blocks with 16, 32, and 64 channels, followed by average pooling and a fully connected classifier. | 60,466 |
| `deep` | Adds a 64-channel 3 × 3 convolution, BatchNorm, and ReLU before the final average pooling. | 97,458 |
| `mouth` | Combines full-face features with a separate CNN branch operating on a fixed 24 × 32 lower-face crop. | 89,890 |
| `aligned` | Uses the face-and-mouth architecture with eye-based alignment during preprocessing and inference. | 89,890 |

The lower-face branch uses rows `23:47` and columns `8:40` of the 48 × 48 input. Its features are concatenated with the full-face features before classification.

The alignment pipeline detects an eye pair and applies rotation, scaling, and translation. In the output, the eye centers are 16 pixels apart and their midpoint is at `(24, 19)`. Images without a suitable eye pair use the ordinary face crop. Alignment was applied to 1,480 of 3,847 retained images, including 210 of the 578 test images.

![Example of eye-based face alignment](results/experiments/face_alignment.png)

## Training and Evaluation

The image-level stratified split uses seed **42** and contains:

| Split | Images | No smile | Smile |
| --- | ---: | ---: | ---: |
| Training | 2,692 | 1,234 | 1,458 |
| Validation | 577 | 264 | 313 |
| Test | 578 | 265 | 313 |

All recorded experiments use 18 epochs, batches of 64, Adam with a learning rate of 0.001, cross-entropy loss, and random horizontal flips on the training split. Checkpoints are selected by validation accuracy, with lower validation loss breaking ties. Each experiment's test metrics are computed after loading its selected checkpoint.

```bash
# Train the original model used by the default application
python train.py

# Train the baseline comparison run and the additional variants
python train.py --model baseline --output results/experiments/baseline
python train.py --model deep
python train.py --model mouth
python train.py --model aligned

# Generate the comparison table and preprocessing illustrations
python compare_models.py
```

Run both preprocessing commands first when reproducing all experiments. `compare_models.py` expects completed results for all four models and both prepared datasets.

To check the training workflow with a short run in a separate output directory:

```bash
python train.py --epochs 1 --output results/smoke
```

## Recorded Results

All four models were evaluated on the same 578 test image IDs. The aligned variant uses normalized crops where eye detection succeeds and ordinary crops for the remaining images.

| Model | Best epoch | Validation accuracy | Test accuracy | Correct | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original CNN | 17 | 91.85% | 90.83% | 525/578 | 90.77% |
| Deeper CNN | 17 | 91.85% | 91.18% | 527/578 | 91.13% |
| Face + Mouth CNN | 18 | 90.81% | **91.35%** | **528/578** | **91.26%** |
| Aligned Face + Mouth CNN | 18 | **92.37%** | 91.18% | 527/578 | 91.11% |

The majority-class test baseline is **54.15%**. The face-and-mouth model gains three correct predictions over the original CNN. Compared with the face-and-mouth model, alignment increases validation accuracy by 1.56 percentage points and decreases test accuracy by 0.17 percentage points, equivalent to one test image.

| Model | Missed smiles | Non-smiles predicted as smiles |
| --- | ---: | ---: |
| Original CNN | 27 | 26 |
| Deeper CNN | 29 | 22 |
| Face + Mouth CNN | 19 | 31 |
| Aligned Face + Mouth CNN | 25 | 26 |

The original CNN is the application's default. Among the two single-branch models it has equal validation accuracy, lower validation loss, and fewer parameters. Every variant is available through the model selector.

Each training run saves a checkpoint, `metrics.json`, `history.csv`, learning curves, a confusion matrix, and example images. The comparison data are available in [model_comparison.csv](results/experiments/model_comparison.csv).

![Original CNN training and validation curves](results/learning_curves.png)

## Limitations

- Results come from one image-level split and one training run per model. The small differences between models need further evaluation across runs.
- Person identities are unavailable in the supplied labels, so the split does not establish identity-disjoint evaluation.
- Classification is conditional on successful face detection. Small, occluded, or strongly rotated faces may be missed.
- Eye-based alignment depends on detecting a plausible eye pair. It corrects in-plane rotation and standardizes eye positions; profile views remain difficult.
- The fixed lower-face crop can include a different region when the head is rotated or the initial face crop is inaccurate.
- The included portrait clip exposes missed subtle smiles. The demo videos have no frame-by-frame reference labels, so no numerical video accuracy is reported.

## Project Structure

```text
.
├── app.py                  # Tkinter interface and playback controls
├── Start_HappyFace.bat      # Windows launcher
├── smile.py                # Shared preprocessing and original CNN
├── model_variants.py       # Model definitions and checkpoint loading
├── face_alignment.py       # Eye detection and geometric normalization
├── prepare_data.py         # Dataset validation and crop preparation
├── train.py                # Training, checkpoint selection, and evaluation
├── video.py                # Frame annotation and command-line inference
├── compare_models.py       # Comparison table and preprocessing figures
├── requirements.txt
├── data/                   # GENKI-4K archive and prepared arrays
├── demo/                   # Input clips
└── results/                # Weights, metrics, plots, and annotated clips
    └── experiments/         # baseline, deep, mouth, and aligned runs
```

## Data and Media Credits

- **The MPLab GENKI Database, GENKI-4K Subset**, Machine Perception Laboratory, University of California, San Diego. [Official dataset page](https://mplab.ucsd.edu/398/)
- **Dublin Castle, Ireland: Check in with Vice President Biden**, The White House, public domain. `demo/dublin.mp4` is an eight-second excerpt starting at 00:01:12, resized and exported without audio. The annotated version adds model predictions. [Source video and attribution](https://commons.wikimedia.org/wiki/File:Dublin_Castle,_Ireland-_Check_in_with_Vice_President_Biden.webm)
- **20140529 - Smiling**, Clément Bucco-Lechat, licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). `demo/portrait.webm` is the source clip. `results/portrait_annotated.mp4` adds model labels and boxes and removes audio; the adapted video is shared under the same license. [Source video and attribution](https://commons.wikimedia.org/wiki/File:20140529_-_Smiling.webm)

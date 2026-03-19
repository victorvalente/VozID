# VozID

**B2B Voice Authentication & Forensic Integrity Platform**

VozID is a comprehensive platform designed for secure voice authentication and forensic analysis, providing robust anti-spoofing and machine learning-powered audio validation.

## Features
- **Voice Authentication**: Powered by SpeechBrain and state-of-the-art ML models.
- **Spoofing Detection**: Deep learning-based anti-spoofing to detect synthetic or altered audio.
- **Cryptographic Integrity**: Assures audio integrity via checksums and secure hashing.
- **Forensic Audio Analysis**: Detailed reporting on voice segment validity and alterations.

## Databases & Datasets Used

VozID integrates the following database and datasets for its core features and validation:

### Backend Database
- **Qdrant**: Used as our primary vector database for high-performance audio embedding persistence and rapid similarity search during biometric verification.

### Evaluation Datasets
We evaluate and benchmark our models across multiple industry-standard datasets:
- **Speaker Verification**: VoxCeleb2, TidyVoiceX (ASV from Mozilla Common Voice), CN-Celeb, HI-MIA, and Speaker Recognition Audio Kaggle dataset.
- **Anti-Spoofing & Liveness**: ASVspoof 2021, ASVspoof 5 Challenge tracks, and Real vs Fake Human Voice (Deepfake datasets).
- **Speech Recognition**: LibriSpeech (clean & full corpus) and TensorFlow Speech Commands.

## Getting Started

1. **Install Dependencies:**
   ```bash
   pip install -e .
   ```

2. **For Development (Includes Testing & Portals):**
   ```bash
   pip install -e ".[dev,portal,vector-store]"
   ```

## Running the Dashboard

VozID includes an interactive Admin Portal built with Streamlit to test the biometric engine, upload audio, and check anti-spoofing results visually.

To launch the dashboard, run:
```bash
PYTHONPATH=src:. streamlit run portal/app.py
```
*Note: The dashboard usually opens automatically at `http://localhost:8501`.*

## Running Tests

To run the complete suite of unit and integration tests:
```bash
PYTHONPATH=src:. pytest tests/
```
*(To run only validation tests, use `pytest tests/validation/`; for unit tests use `pytest tests/unit/`)*

## Documentation
Please check the `docs/` folder for a simplified overview of the architecture and modules.

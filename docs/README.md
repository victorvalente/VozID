# VozID Architecture Overview

VozID provides a robust modular pipeline for voice verification and forensic integrity:

## Core Components
- **API Layer**: Built with FastAPI. Handles secure multipart audio uploads and routes requests.
- **DSP & Audio**: Uses Librosa, Soundfile, and WebRTC VAD to normalize and detect voice activity.
- **Anti-Spoofing Engine**: Deep learning models (Transformers, Scikit-learn) to detect synthesized or replayed audio.
- **ML & Voice Recognition**: Leverages Torch, SpeechBrain, and Whisper for speaker embedding and transcription.
- **Cryptography**: Assures audio integrity via secure hashing and validation.

## Pipeline Flow
1. **Ingestion**: Audio is uploaded to the backend API.
2. **Preprocessing**: VAD (Voice Activity Detection) isolates the speech segments and normalizes audio.
3. **Validation**: The Anti-Spoofing engine evaluates the segment for deepfake or replay traits.
4. **Authentication**: Voice embeddings are generated and compared against stored templates.
5. **Reporting**: A forensic integrity report is compiled with the final authentication results.

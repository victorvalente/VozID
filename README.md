# VozID

**B2B Voice Authentication & Forensic Integrity Platform**

VozID is a comprehensive platform designed for secure voice authentication and forensic analysis, providing robust anti-spoofing and machine learning-powered audio validation.

## Features
- **Voice Authentication**: Powered by SpeechBrain and state-of-the-art ML models.
- **Spoofing Detection**: Deep learning-based anti-spoofing to detect synthetic or altered audio.
- **Cryptographic Integrity**: Assures audio integrity via checksums and secure hashing.
- **Forensic Audio Analysis**: Detailed reporting on voice segment validity and alterations.

## Getting Started

1. **Install Dependencies:**
   ```bash
   pip install -e .
   ```

2. **For Development (Includes Testing & Portals):**
   ```bash
   pip install -e ".[dev,portal,vector-store]"
   ```

3. **Run Tests:**
   ```bash
   pytest
   ```

## Documentation
Please check the `docs/` folder for a simplified overview of the architecture and modules.

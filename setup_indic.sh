#!/bin/bash
# setup_indic.sh - Setup script for Indian language support

set -e

echo "Setting up SadTalker with Indian Language Support..."

# Create conda environment
conda create -n sadtalker-indic python=3.9 -y
conda activate sadtalker-indic

# Install PyTorch with CUDA support
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# Install requirements
pip install -r requirements.txt

# Install espeak-ng for phoneme extraction
# Ubuntu/Debian
if command -v apt-get &> /dev/null; then
    sudo apt-get update
    sudo apt-get install -y espeak-ng libespeak-ng-dev
elif command -v brew &> /dev/null; then
    # macOS
    brew install espeak
else
    echo "Warning: Could not install espeak-ng. Please install it manually."
fi

# Download Indic Wav2Vec model
echo "Downloading Indic Wav2Vec model..."
python -c "
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
Wav2Vec2Processor.from_pretrained('ai4bharat/indic-wav2vec-v1')
Wav2Vec2ForCTC.from_pretrained('ai4bharat/indic-wav2vec-v1')
print('Indic Wav2Vec model downloaded successfully.')
"

# Download SadTalker checkpoints
echo "Downloading SadTalker checkpoints..."
if [ -f scripts/download_models.sh ]; then
    bash scripts/download_models.sh
else
    echo "Warning: scripts/download_models.sh not found. Please download model checkpoints manually."
fi

# Create necessary directories
mkdir -p results
mkdir -p checkpoints/BFM_Fitting

echo "Setup complete!"
echo "Run with:"
echo "  python inference_indic.py --source_image path/to/image.jpg --driven_audio path/to/audio.wav --language hi"
echo "Or launch the web UI:"
echo "  python app_indic.py"

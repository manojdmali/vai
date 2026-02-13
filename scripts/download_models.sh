#!/bin/bash
# scripts/download_models.sh
# Download required model checkpoints for SadTalker Indian Language Edition

set -e

CHECKPOINT_DIR="./checkpoints"
mkdir -p "$CHECKPOINT_DIR"
mkdir -p "$CHECKPOINT_DIR/BFM_Fitting"

echo "Downloading model checkpoints..."

# dlib face landmark detector
if [ ! -f "$CHECKPOINT_DIR/shape_predictor_68_face_landmarks.dat" ]; then
    echo "Downloading dlib face landmark model..."
    wget -q -O "$CHECKPOINT_DIR/shape_predictor_68_face_landmarks.dat.bz2" \
        "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    bunzip2 "$CHECKPOINT_DIR/shape_predictor_68_face_landmarks.dat.bz2"
    echo "  -> shape_predictor_68_face_landmarks.dat downloaded"
else
    echo "  -> shape_predictor_68_face_landmarks.dat already exists"
fi

echo ""
echo "NOTE: The following checkpoints require manual download:"
echo "  - checkpoints/epoch_20.pth (3D face reconstruction)"
echo "  - checkpoints/auido2pose_00140-model.pth (audio2pose model)"
echo "  - checkpoints/auido2exp_00300-model.pth (audio2exp model)"
echo "  - checkpoints/wav2lip.pth (Wav2Lip model)"
echo "  - checkpoints/facevid2vid_00189-model.pth.tar (face renderer)"
echo "  - checkpoints/mapping_00229-model.pth.tar (mapping network)"
echo ""
echo "Please download these from the SadTalker project releases or"
echo "train your own models using the training scripts."
echo ""
echo "Checkpoint download complete."

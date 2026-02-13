#!/usr/bin/env python3
# inference_indic.py
# Main inference script optimized for Indian languages

import sys
import os
import torch
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.indic_language_utils import IndicLanguageProcessor


def main(args):
    # Initialize device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Initialize Indian language processor
    indic_processor = IndicLanguageProcessor()

    # Check if audio is Indian language
    lang_code = args.language if args.language else 'auto'

    # Step 1: Preprocess image
    print("Step 1: Preprocessing source image...")

    pic_path = args.source_image
    first_frame_dir = os.path.join(args.result_dir, 'first_frame_dir')
    os.makedirs(first_frame_dir, exist_ok=True)

    # Import preprocessing utilities
    from src.utils.preprocess import CropAndExtract

    preprocess_model = CropAndExtract(
        args.path_of_lm_croper,
        args.path_of_net_recon,
        args.dir_of_BFM_fitting,
        device,
    )

    first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
        pic_path,
        first_frame_dir,
        args.preprocess,
        source_image_flag=True,
        pic_size=args.size,
    )

    if first_coeff_path is None:
        print("Error: Failed to process source image")
        return

    print(f"First coeff path: {first_coeff_path}")

    # Step 2: Process audio with Indian language optimization
    print(f"Step 2: Processing audio for language: {lang_code}...")

    # Use enhanced audio encoder for Indian languages
    if lang_code in indic_processor.SUPPORTED_LANGUAGES or lang_code == 'auto':
        from src.audio2pose_models.audio_encoder_indic import IndicAudioEncoder
        audio_encoder = IndicAudioEncoder(
            device=device, use_indic_wav2vec=True
        )
    else:
        from src.audio2pose_models.audio_encoder import AudioEncoder
        audio_encoder = AudioEncoder(args.wav2lip_checkpoint, device)

    # Step 3: Audio to 3DMM coefficients
    print("Step 3: Converting audio to 3DMM coefficients...")

    from src.test_audio2coeff import Audio2Coeff
    from src.generate_batch import get_data

    audio_to_coeff = Audio2Coeff(
        args.audio2pose_checkpoint,
        args.audio2pose_yaml_path,
        args.audio2exp_checkpoint,
        args.audio2exp_yaml_path,
        args.wav2lip_checkpoint,
        device,
        use_indic=args.use_indic_features,
    )

    ref_eyeblink_coeff_path = None
    if args.ref_eyeblink is not None:
        ref_eyeblink_coeff_path = preprocess_model.generate(
            args.ref_eyeblink,
            first_frame_dir,
            args.preprocess,
            source_image_flag=False,
        )

    batch = get_data(
        first_coeff_path,
        args.driven_audio,
        device,
        ref_eyeblink_coeff_path=ref_eyeblink_coeff_path,
        still=args.still,
        idlemode=args.idlemode,
        length_of_audio=args.length_of_audio,
        use_blink=args.use_blink,
    )

    coeff_path = audio_to_coeff.generate(
        batch, args.result_dir, args.pose_style, args.exp_scale
    )

    # Step 4: Generate face render
    print("Step 4: Generating face animation...")

    from src.generate_facerender_batch import get_facerender_data
    from src.facerender.animate import AnimateFromCoeff

    facerender_batch = get_facerender_data(
        coeff_path,
        crop_pic_path,
        first_coeff_path,
        args.batch_size,
        args.input_yaw,
        args.input_pitch,
        args.input_roll,
        expression_scale=args.exp_scale,
        still_mode=args.still,
        preprocess=args.preprocess,
        size=args.size,
    )

    animate_from_coeff = AnimateFromCoeff(
        args.free_view_checkpoint,
        args.mappingnet_checkpoint,
        args.facerender_yaml,
        device,
    )

    animate_from_coeff.generate(
        facerender_batch,
        args.result_dir,
        args.file_name,
        args.preprocess,
        args.size,
        fps=args.fps,
    )

    output_path = os.path.join(args.result_dir, f"{args.file_name}.mp4")
    print(f"Success! Video saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='SadTalker Optimized for Indian Languages'
    )

    # Paths
    parser.add_argument(
        "--source_image", type=str, required=True,
        help="Path to source image",
    )
    parser.add_argument(
        "--driven_audio", type=str, required=True,
        help="Path to audio file",
    )
    parser.add_argument(
        "--result_dir", type=str, default="./results/",
        help="Output directory",
    )
    parser.add_argument(
        "--file_name", type=str, default="output",
        help="Output file name",
    )

    # Model checkpoints
    parser.add_argument(
        "--path_of_lm_croper", type=str,
        default="./checkpoints/shape_predictor_68_face_landmarks.dat",
    )
    parser.add_argument(
        "--path_of_net_recon", type=str,
        default="./checkpoints/epoch_20.pth",
    )
    parser.add_argument(
        "--dir_of_BFM_fitting", type=str,
        default="./checkpoints/BFM_Fitting",
    )
    parser.add_argument(
        "--audio2pose_checkpoint", type=str,
        default="./checkpoints/auido2pose_00140-model.pth",
    )
    parser.add_argument(
        "--audio2pose_yaml_path", type=str,
        default="./src/config/auido2pose.yaml",
    )
    parser.add_argument(
        "--audio2exp_checkpoint", type=str,
        default="./checkpoints/auido2exp_00300-model.pth",
    )
    parser.add_argument(
        "--audio2exp_yaml_path", type=str,
        default="./src/config/auido2exp.yaml",
    )
    parser.add_argument(
        "--wav2lip_checkpoint", type=str,
        default="./checkpoints/wav2lip.pth",
    )
    parser.add_argument(
        "--free_view_checkpoint", type=str,
        default="./checkpoints/facevid2vid_00189-model.pth.tar",
    )
    parser.add_argument(
        "--mappingnet_checkpoint", type=str,
        default="./checkpoints/mapping_00229-model.pth.tar",
    )
    parser.add_argument(
        "--facerender_yaml", type=str,
        default="./src/config/facerender.yaml",
    )

    # Indian language specific
    parser.add_argument(
        "--language", type=str, default="auto",
        choices=[
            'auto', 'hi', 'ta', 'te', 'bn', 'mr', 'gu',
            'kn', 'ml', 'pa', 'or', 'as', 'ur', 'sa',
        ],
        help="Language code for Indian languages",
    )
    parser.add_argument(
        "--use_indic_features", action="store_true", default=True,
        help="Use optimized features for Indian languages",
    )

    # Generation settings
    parser.add_argument(
        "--preprocess", type=str, default="crop",
        choices=['crop', 'extcrop', 'resize', 'full', 'extfull'],
    )
    parser.add_argument(
        "--still", action="store_true",
        help="Still mode (no head movement)",
    )
    parser.add_argument(
        "--idlemode", action="store_true",
        help="Idle mode",
    )
    parser.add_argument(
        "--use_blink", action="store_true", default=True,
        help="Enable eye blinking",
    )
    parser.add_argument(
        "--exp_scale", type=float, default=1.0,
        help="Expression scale",
    )
    parser.add_argument(
        "--pose_style", type=int, default=0,
        help="Pose style",
    )
    parser.add_argument(
        "--size", type=int, default=256, choices=[256, 512],
        help="Output size",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size",
    )
    parser.add_argument(
        "--fps", type=int, default=25,
        help="FPS of output video",
    )
    parser.add_argument(
        "--length_of_audio", type=int, default=0,
        help="Length of audio to process (0 for full)",
    )

    # Optional inputs
    parser.add_argument(
        "--ref_eyeblink", type=str, default=None,
        help="Reference video for eye blinking",
    )
    parser.add_argument(
        "--input_yaw", type=int, nargs='+', default=None,
        help="Input yaw angles",
    )
    parser.add_argument(
        "--input_pitch", type=int, nargs='+', default=None,
        help="Input pitch angles",
    )
    parser.add_argument(
        "--input_roll", type=int, nargs='+', default=None,
        help="Input roll angles",
    )

    args = parser.parse_args()

    # Create result directory
    os.makedirs(args.result_dir, exist_ok=True)

    main(args)

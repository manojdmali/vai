#!/usr/bin/env python3
# app_indic.py - Gradio Web UI for Indian Languages

import gradio as gr
import os
import torch
from inference_indic import main as inference
import argparse


def generate_talking_face(
    image, audio, language, preprocess, still_mode, expression_scale, size
):
    """
    Generate talking face video with Indian language support.
    """
    # Create args namespace with all required parameters
    args = argparse.Namespace()
    args.source_image = image
    args.driven_audio = audio
    args.result_dir = "./results/"
    args.file_name = "indic_output"
    args.language = language
    args.preprocess = preprocess
    args.still = still_mode
    args.exp_scale = expression_scale
    args.size = size
    args.use_indic_features = True

    # Model paths (default)
    args.path_of_lm_croper = (
        "./checkpoints/shape_predictor_68_face_landmarks.dat"
    )
    args.path_of_net_recon = "./checkpoints/epoch_20.pth"
    args.dir_of_BFM_fitting = "./checkpoints/BFM_Fitting"
    args.audio2pose_checkpoint = (
        "./checkpoints/auido2pose_00140-model.pth"
    )
    args.audio2pose_yaml_path = "./src/config/auido2pose.yaml"
    args.audio2exp_checkpoint = (
        "./checkpoints/auido2exp_00300-model.pth"
    )
    args.audio2exp_yaml_path = "./src/config/auido2exp.yaml"
    args.wav2lip_checkpoint = "./checkpoints/wav2lip.pth"
    args.free_view_checkpoint = (
        "./checkpoints/facevid2vid_00189-model.pth.tar"
    )
    args.mappingnet_checkpoint = (
        "./checkpoints/mapping_00229-model.pth.tar"
    )
    args.facerender_yaml = "./src/config/facerender.yaml"
    args.ref_eyeblink = None
    args.idlemode = False
    args.use_blink = True
    args.pose_style = 0
    args.batch_size = 1
    args.fps = 25
    args.length_of_audio = 0
    args.input_yaw = None
    args.input_pitch = None
    args.input_roll = None

    try:
        inference(args)
        output_path = os.path.join(args.result_dir, f"{args.file_name}.mp4")
        return output_path
    except Exception as e:
        return f"Error: {str(e)}"


# Create Gradio interface
with gr.Blocks(title="SadTalker - Indian Language Edition") as demo:
    gr.Markdown("""
    # SadTalker - Indian Language Edition

    Generate realistic talking face videos optimized for Indian languages.

    **Supported Languages:** Hindi, Tamil, Telugu, Bengali, Marathi,
    Gujarati, Kannada, Malayalam, Punjabi, Odia, Assamese, Urdu, Sanskrit

    **Features:**
    - Enhanced phoneme extraction for Indian languages
    - Noise reduction optimized for Indian audio recordings
    - Better handling of Indian facial features
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Upload Source Image", type="filepath"
            )
            audio_input = gr.Audio(
                label="Upload Audio (WAV format)", type="filepath"
            )

            with gr.Row():
                language = gr.Dropdown(
                    choices=[
                        'auto', 'hi', 'ta', 'te', 'bn', 'mr', 'gu',
                        'kn', 'ml', 'pa', 'or', 'as', 'ur', 'sa',
                    ],
                    value='auto',
                    label="Language",
                )
                preprocess = gr.Dropdown(
                    choices=[
                        'crop', 'extcrop', 'resize', 'full', 'extfull',
                    ],
                    value='crop',
                    label="Preprocess Mode",
                )

            with gr.Row():
                still_mode = gr.Checkbox(
                    label="Still Mode (No Head Movement)", value=False
                )
                expression_scale = gr.Slider(
                    0.5, 2.0, value=1.0, step=0.1,
                    label="Expression Scale",
                )
                size = gr.Radio(
                    choices=[256, 512], value=256, label="Output Size"
                )

            generate_btn = gr.Button(
                "Generate Talking Face", variant="primary"
            )

        with gr.Column():
            video_output = gr.Video(label="Generated Video")

    generate_btn.click(
        fn=generate_talking_face,
        inputs=[
            image_input, audio_input, language, preprocess,
            still_mode, expression_scale, size,
        ],
        outputs=video_output,
    )

    gr.Markdown("""
    ### Tips for Best Results:
    1. **Image:** Use a clear, front-facing portrait photo with good lighting
    2. **Audio:** Use clear audio without background noise (16kHz+ recommended)
    3. **Language:** Select the correct language for better lip-sync accuracy
    4. **Preprocessing:** Use 'crop' for face-focused videos, 'full' for full-body
    """)

if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0")

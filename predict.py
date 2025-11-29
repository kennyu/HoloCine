"""
HoloCine Cog Predictor

Exposes HoloCine text-to-video generation via Cog's HTTP API.
Supports both structured input (global_caption + shot_captions) and raw prompt modes.
"""

import os
import torch
from typing import Optional, List
from cog import BasePredictor, Input, Path

from diffsynth import save_video
from diffsynth.pipelines.wan_video_holocine import WanVideoHoloCinePipeline, ModelConfig


def enforce_4t_plus_1(n: int) -> int:
    """Forces an integer 'n' to the closest 4t+1 form."""
    t = round((n - 1) / 4)
    return 4 * t + 1


def prepare_multishot_inputs(
    global_caption: str,
    shot_captions: List[str],
    total_frames: int,
    custom_shot_cut_frames: Optional[List[int]] = None
) -> dict:
    """Prepares inference parameters from structured inputs."""
    num_shots = len(shot_captions)

    if "This scene contains" not in global_caption:
        global_caption = global_caption.strip() + f" This scene contains {num_shots} shots."

    per_shot_string = " [shot cut] ".join(shot_captions)
    prompt = f"[global caption] {global_caption} [per shot caption] {per_shot_string}"

    processed_total_frames = enforce_4t_plus_1(total_frames)

    num_cuts = num_shots - 1
    processed_shot_cuts = []

    if custom_shot_cut_frames:
        for frame in custom_shot_cut_frames:
            processed_shot_cuts.append(enforce_4t_plus_1(frame))
    else:
        if num_cuts > 0:
            ideal_step = processed_total_frames / num_shots
            for i in range(1, num_shots):
                approx_cut_frame = i * ideal_step
                processed_shot_cuts.append(enforce_4t_plus_1(round(approx_cut_frame)))

    processed_shot_cuts = sorted(list(set(processed_shot_cuts)))
    processed_shot_cuts = [f for f in processed_shot_cuts if 0 < f < processed_total_frames]

    return {
        "prompt": prompt,
        "shot_cut_frames": processed_shot_cuts,
        "num_frames": processed_total_frames
    }


class Predictor(BasePredictor):
    """HoloCine Text-to-Video Predictor"""

    def setup(self) -> None:
        """Load models into GPU memory. Called once at container startup."""
        print("Loading HoloCine models...")

        self.device = "cuda"
        self.torch_dtype = torch.bfloat16

        # Model checkpoint paths (baked into container)
        checkpoint_base = "/src/checkpoints"

        # Load full attention pipeline (default)
        print("Loading full attention pipeline...")
        self.pipe_full = WanVideoHoloCinePipeline.from_pretrained(
            torch_dtype=self.torch_dtype,
            device=self.device,
            model_configs=[
                ModelConfig(
                    path=f"{checkpoint_base}/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth",
                    offload_device="cpu"
                ),
                ModelConfig(
                    path=f"{checkpoint_base}/HoloCine_dit/full/full_high_noise.safetensors",
                    offload_device="cpu"
                ),
                ModelConfig(
                    path=f"{checkpoint_base}/HoloCine_dit/full/full_low_noise.safetensors",
                    offload_device="cpu"
                ),
                ModelConfig(
                    path=f"{checkpoint_base}/Wan2.2-T2V-A14B/Wan2.1_VAE.pth",
                    offload_device="cpu"
                ),
            ],
        )
        self.pipe_full.enable_vram_management()
        self.pipe_full.to(self.device)

        # Load sparse attention pipeline (if models exist)
        sparse_high = f"{checkpoint_base}/HoloCine_dit/sparse/sparse_high_noise.safetensors"
        if os.path.exists(sparse_high):
            print("Loading sparse attention pipeline...")
            self.pipe_sparse = WanVideoHoloCinePipeline.from_pretrained(
                torch_dtype=self.torch_dtype,
                device=self.device,
                model_configs=[
                    ModelConfig(
                        path=f"{checkpoint_base}/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth",
                        offload_device="cpu"
                    ),
                    ModelConfig(
                        path=f"{checkpoint_base}/HoloCine_dit/sparse/sparse_high_noise.safetensors",
                        offload_device="cpu"
                    ),
                    ModelConfig(
                        path=f"{checkpoint_base}/HoloCine_dit/sparse/sparse_low_noise.safetensors",
                        offload_device="cpu"
                    ),
                    ModelConfig(
                        path=f"{checkpoint_base}/Wan2.2-T2V-A14B/Wan2.1_VAE.pth",
                        offload_device="cpu"
                    ),
                ],
            )
            self.pipe_sparse.dit.use_sparse_self_attn = True
            self.pipe_sparse.enable_vram_management()
            self.pipe_sparse.to(self.device)
            print("Sparse attention pipeline loaded!")
        else:
            self.pipe_sparse = None
            print("Sparse attention models not found, sparse mode disabled")

        print("All models loaded successfully!")

    def predict(
        self,
        # Prompt inputs - supports BOTH modes
        prompt: str = Input(
            description="Raw prompt in HoloCine format: '[global caption] ... [per shot caption] ... [shot cut] ...'. Use this OR global_caption+shot_captions.",
            default=None,
        ),
        global_caption: str = Input(
            description="(Structured mode) Global scene description including characters and setting. Use with shot_captions.",
            default=None,
        ),
        shot_captions: str = Input(
            description="(Structured mode) Pipe-separated shot descriptions, e.g., 'Shot 1 desc|Shot 2 desc|Shot 3 desc'",
            default=None,
        ),

        # Video parameters
        num_frames: int = Input(
            description="Total frames to generate. Will be adjusted to 4t+1 form. 241=16s, 121=8s, 81=5s at 15fps",
            default=241,
            ge=25,
            le=481,
        ),
        shot_cut_frames: str = Input(
            description="Comma-separated frame numbers for shot cuts, e.g., '49,97,145'. Auto-calculated if not provided.",
            default=None,
        ),

        # Generation parameters
        height: int = Input(
            description="Video height in pixels",
            default=480,
            ge=256,
            le=720,
        ),
        width: int = Input(
            description="Video width in pixels",
            default=832,
            ge=256,
            le=1280,
        ),
        num_inference_steps: int = Input(
            description="Number of denoising steps. Higher = better quality but slower",
            default=50,
            ge=20,
            le=100,
        ),
        seed: int = Input(
            description="Random seed for reproducibility. -1 for random",
            default=-1,
        ),
        cfg_scale: float = Input(
            description="Classifier-free guidance scale",
            default=5.0,
            ge=1.0,
            le=15.0,
        ),

        # Output parameters
        fps: int = Input(
            description="Output video frames per second",
            default=15,
            ge=8,
            le=30,
        ),

        # Mode selection
        attention_mode: str = Input(
            description="Attention mode: 'full' (better quality, default) or 'sparse' (faster)",
            default="full",
            choices=["full", "sparse"],
        ),

        # Negative prompt
        negative_prompt: str = Input(
            description="Negative prompt to avoid certain elements",
            default="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
        ),
    ) -> Path:
        """Generate a multi-shot cinematic video from text prompts."""

        # Validate input mode
        if prompt is None and global_caption is None:
            raise ValueError("Must provide either 'prompt' OR 'global_caption' + 'shot_captions'")

        if prompt and global_caption:
            raise ValueError("Provide either 'prompt' OR 'global_caption', not both")

        if global_caption and not shot_captions:
            raise ValueError("When using global_caption, you must also provide shot_captions")

        # Select pipeline
        if attention_mode == "sparse":
            if self.pipe_sparse is None:
                raise ValueError("Sparse attention models not available in this build")
            pipe = self.pipe_sparse
            print("Using sparse attention mode (faster)")
        else:
            pipe = self.pipe_full
            print("Using full attention mode (better quality)")

        # Process seed
        if seed == -1:
            seed = torch.randint(0, 2**32, (1,)).item()
        print(f"Using seed: {seed}")

        # Build pipeline kwargs
        pipe_kwargs = {
            "negative_prompt": negative_prompt,
            "seed": seed,
            "tiled": True,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "cfg_scale": cfg_scale,
        }

        # Process prompt input - BOTH modes supported
        if global_caption and shot_captions:
            # Structured mode
            print("Using structured input mode")
            shot_list = [s.strip() for s in shot_captions.split("|")]
            print(f"  Global caption: {global_caption[:100]}...")
            print(f"  Number of shots: {len(shot_list)}")

            custom_cuts = None
            if shot_cut_frames:
                custom_cuts = [int(f.strip()) for f in shot_cut_frames.split(",")]

            inputs = prepare_multishot_inputs(
                global_caption=global_caption,
                shot_captions=shot_list,
                total_frames=num_frames,
                custom_shot_cut_frames=custom_cuts,
            )
            pipe_kwargs.update(inputs)
        else:
            # Raw prompt mode
            print("Using raw prompt mode")
            pipe_kwargs["prompt"] = prompt
            pipe_kwargs["num_frames"] = enforce_4t_plus_1(num_frames)

            if shot_cut_frames:
                cuts = [enforce_4t_plus_1(int(f.strip())) for f in shot_cut_frames.split(",")]
                pipe_kwargs["shot_cut_frames"] = cuts

        # Generate video
        final_frames = pipe_kwargs.get("num_frames", enforce_4t_plus_1(num_frames))
        print(f"Generating video: {final_frames} frames at {width}x{height}")
        print(f"Shot cuts: {pipe_kwargs.get('shot_cut_frames', 'auto')}")

        video_frames = pipe(**pipe_kwargs)

        # Save output
        output_path = "/tmp/output.mp4"
        save_video(video_frames, output_path, fps=fps, quality=5)

        print(f"Video saved to {output_path}")
        return Path(output_path)

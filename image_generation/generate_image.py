# =================================================================================================
# GUIDANCE ON BACKGROUND EXECUTION
# =================================================================================================
# Problem: This script may pause or be suspended if you lock your Windows computer.
#
# Cause: This is an Operating System behavior, not a Python code issue. When a Windows
# session is locked, the OS may de-prioritize or suspend GPU-intensive processes to save
# power and free up resources for the lock screen and other background services.
#
# Solutions for Long-Running Tasks:
# 1. Adjust Power & Sleep Settings: The simplest solution is to go to your Windows Power &
#    Sleep settings and set your computer to never sleep when plugged in. This will
#    prevent it from suspending processes.
# 2. Use Windows Subsystem for Linux (WSL): For more robust, server-like execution, you
#    can run this script inside WSL. Within WSL, you can use tools like `tmux` or `screen`
#    to create persistent sessions that will continue to run even if you close the terminal.
# 3. Dedicated Server / Cloud VM (Professional Standard): For unattended, mission-critical,
#    or very long-running AI tasks, the professional standard is to use a dedicated Linux
#    server or a cloud VM (e.g., on AWS, GCP, Azure). These are designed for 24/7 operation.
# =================================================================================================

import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image
import os
import sys
import argparse
import math
import time
from datetime import datetime

class Logger:
    """A simple markdown logger to track the generation process and analytics."""
    def __init__(self, log_path):
        self.log_path = log_path
        self.start_time = time.time()
        self.image_count = 0
        with open(self.log_path, 'w') as f:
            f.write("# Stable Diffusion XL Generation Log\n\n")

    def log_header(self, config_path, config):
        with open(self.log_path, 'a') as f:
            f.write("## Run Details\n")
            f.write(f"- **Input Config:** `{config_path}`\n")
            f.write(f"- **Start Time:** {datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n---\n\n")
            f.write("## Configuration Summary\n")
            f.write(f"- **Model ID:** `{config['model_id']}`\n")
            f.write(f"- **Prompt:** {config['prompt']}\n")
            f.write(f"- **Negative Prompt:** {config['negative_prompt']}\n")
            f.write("\n---\n\n")
            f.write("## Generation Log\n\n")
            f.write("| Timestamp | Type | File Path | Resolution | Steps | Scale | Seed | Time Taken (s) |\n")
            f.write("|-----------|------|-----------|------------|-------|-------|------|----------------|\n")
    
    def log_image_generation(self, image_type, file_path, width, height, steps, scale, seed, time_taken):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        relative_path = os.path.relpath(file_path, os.path.dirname(self.log_path))
        log_entry = (
            f"| {timestamp} | {image_type} | `{relative_path}` | {width}x{height} | "
            f"{steps} | {scale} | {seed} | {time_taken:.2f} |\n"
        )
        with open(self.log_path, 'a') as f:
            f.write(log_entry)
        if image_type == "Final Image":
            self.image_count += 1

    def log_footer(self):
        end_time = time.time()
        total_time = end_time - self.start_time
        with open(self.log_path, 'a') as f:
            f.write("\n---\n\n")
            f.write("## Run Summary\n")
            f.write(f"- **End Time:** {datetime.fromtimestamp(end_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Total Time Taken:** {total_time:.2f} seconds\n")
            f.write(f"- **Total Final Images Generated:** {self.image_count}\n")
        print(f"Log file saved to {self.log_path}")

class StepCallback:
    """Callback to save intermediate images using the modern diffusers API."""
    def __init__(self, output_dir, base_filename, total_steps, config, logger):
        self.output_dir = output_dir
        self.base_filename = base_filename
        self.config = config
        self.logger = logger
        # Zero-padding based on the total number of steps for correct sorting
        self.step_padding = len(str(total_steps))

    def __call__(self, pipe, step_index, timestep, callback_kwargs):
        """Called at each denoising step, extracts latents from callback_kwargs."""
        start_time = time.time()
        # The callback is called after each step, so the step_index is 0-based.
        # We use a 1-based index for filenames and logging for human readability.
        current_step_for_filename = step_index + 1
        
        if current_step_for_filename % self.config.get('save_every_n_steps', 1) == 0:
            try:
                # 1. Bug Fix: Correctly extract latents from the dictionary
                latents = callback_kwargs["latents"]

                # Decode the latents to get the image using the provided 'pipe'
                with torch.no_grad():
                    latents_scaled = 1 / pipe.vae.config.scaling_factor * latents
                    image = pipe.vae.decode(latents_scaled).sample
                
                # Convert to PIL image
                image = (image / 2 + 0.5).clamp(0, 1)
                image = image.cpu().permute(0, 2, 3, 1).float().numpy()
                image = (image * 255).round().astype("uint8")
                pil_image = Image.fromarray(image[0])
                
                # 3. Feature Enhancement: Zero-padded filenames for correct sorting
                step_str = str(current_step_for_filename).zfill(self.step_padding)
                image_filename = f"{self.base_filename}_step_{step_str}.png"
                image_path = os.path.join(self.output_dir, image_filename)
                pil_image.save(image_path)
                
                # 2. Feature Enhancement: Log the intermediate step
                time_taken = time.time() - start_time
                self.logger.log_image_generation(
                    "Intermediate Step", image_path, pil_image.width, pil_image.height,
                    self.config['num_inference_steps'], self.config['guidance_scale'],
                    self.config['seed'], time_taken
                )
                print(f"Saved intermediate image: {image_filename}")
                    
            except Exception as e:
                print(f"Error in StepCallback at step {current_step_for_filename}: {e}")

        return callback_kwargs

def load_config(filename="prompt_input.txt"):
    """Loads generation parameters from a text file with improved type handling."""
    if not os.path.exists(filename):
        print(f"Error: Configuration file '{filename}' not found.")
        return None

    defaults = {
        'model_id': 'stabilityai/stable-diffusion-xl-base-1.0',
        'prompt': 'a cat sitting on a table',
        'negative_prompt': 'low quality, blurry',
        'width': 1024, 'height': 1024,
        'num_inference_steps': 50, 'guidance_scale': 8.0,
        'seed': -1, 'output_folder': 'generated_image',
        'save_intermediate_steps': False, 'save_every_n_steps': 1
    }
    
    config = {}
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            try:
                key, value = line.split(':', 1)
                config[key.strip()] = value.strip()
            except ValueError:
                print(f"Warning: Skipping malformed line in config: {line}")

    final_config = defaults.copy()
    for key, value in config.items():
        if key in final_config:
            if isinstance(final_config[key], bool):
                final_config[key] = value.lower() in ['true', '1', 'yes', 'on']
            elif isinstance(final_config[key], int):
                try: final_config[key] = int(value)
                except ValueError: print(f"Warning: Could not cast '{value}' to int for {key}, using default {final_config[key]}")
            elif isinstance(final_config[key], float):
                try: final_config[key] = float(value)
                except ValueError: print(f"Warning: Could not cast '{value}' to float for {key}, using default {final_config[key]}")
            else:
                final_config[key] = value
        else:
            print(f"Warning: Unknown configuration key '{key}' found.")
    return final_config

def make_output_filename(config, width, height, steps, suffix=""):
    """Constructs a descriptive, zero-padded output filename."""
    base = config['output_folder'].replace(" ", "_")
    # 3. Feature Enhancement: Zero-pad steps for sorting
    steps_str = str(steps).zfill(len(str(config['num_inference_steps'])))
    param_str = f"{width}x{height}_steps{steps_str}_scale{config['guidance_scale']}"
    if config['seed'] != -1:
        param_str += f"_seed{config['seed']}"
    if suffix:
        param_str += f"_{suffix}"
    return f"{base}_{param_str}.png"

def generate_single_image(pipe, config, width, height, steps, output_dir, suffix, logger):
    """Generate a single image with performance optimizations and detailed logging."""
    start_time = time.time()
    
    # Set up a generator for reproducibility if a seed is provided
    generator = torch.Generator(device=pipe.device).manual_seed(config['seed']) if config['seed'] != -1 else None

    # Prepare callback for intermediate steps
    callback_kwargs = {}
    if config.get('save_intermediate_steps', False):
        base_filename = os.path.splitext(make_output_filename(config, width, height, steps, suffix))[0]
        callback_handler = StepCallback(output_dir, base_filename, steps, config, logger)
        callback_kwargs = {
            "callback_on_step_end": callback_handler,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

    print(f"\n--- Generating Image: {suffix}, steps={steps}, size={width}x{height} ---")
    
    try:
        # 4. Performance Optimization: Use inference_mode to disable gradients
        with torch.inference_mode():
            result = pipe(
                prompt=config['prompt'],
                negative_prompt=config['negative_prompt'],
                width=width, height=height,
                num_inference_steps=steps,
                guidance_scale=config['guidance_scale'],
                generator=generator,
                **callback_kwargs
            )
        image = result.images[0]

        output_filename = make_output_filename(config, width, height, steps, suffix)
        output_path = os.path.join(output_dir, output_filename)
        image.save(output_path)
        
        time_taken = time.time() - start_time
        logger.log_image_generation(
            "Final Image", output_path, width, height, steps,
            config['guidance_scale'], config['seed'], time_taken
        )
        print(f"Final image saved as '{output_path}' in {time_taken:.2f} seconds")
        return image
        
    except Exception as e:
        print(f"An error occurred during image generation: {e}")
        return None

def main(args):
    """Main execution function."""
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.")
        sys.exit(1)

    config = load_config(args.input)
    if not config:
        sys.exit(1)

    # 3. Feature Enhancement: Timestamped output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_output_folder_name = f"{timestamp}_{config['output_folder']}"
    run_output_dir = os.path.join(args.output_dir, run_output_folder_name)
    os.makedirs(run_output_dir, exist_ok=True)
    print(f"Created timestamped output directory: {run_output_dir}")

    # 2. Feature Enhancement: Initialize logger
    log_filename = f"{os.path.splitext(os.path.basename(args.input))[0]}_log.md"
    logger = Logger(os.path.join(run_output_dir, log_filename))
    logger.log_header(os.path.abspath(args.input), config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Using device: {device}")

    # =================================================================================
    # OPTIMIZED MODEL LOADING FOR 8GB VRAM GPUS (Corrected)
    # =================================================================================
    print(f"Loading model: {config['model_id']}...")
    try:
        # Step 1: Download the smaller FP16 (half-precision) variant.
        # This is the single most important optimization for memory (~3.5GB vs ~7GB).
        pipe = StableDiffusionXLPipeline.from_pretrained(
            config['model_id'],
            torch_dtype=torch_dtype,
            use_safetensors=True,
            variant="fp16",
        )
        pipe = pipe.to(device)

        # Step 2: Enable smart VRAM management.
        # This keeps parts of the model on system RAM and moves them to the GPU only when needed.
        # It's slightly slower but essential for preventing "out of memory" errors.
        pipe.enable_sequential_cpu_offload()

        # Step 3: Performance Optimization - Try to compile the UNet with PyTorch 2.0+
        # if hasattr(torch, '__version__') and int(torch.__version__.split('.')[0]) >= 2:
        #     try:
        #         print("PyTorch 2.0+ detected. Attempting to compile the UNet for a speed boost...")
        #         pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
        #         print("UNet compiled successfully.")
        #     except Exception as e:
        #         print(f"Warning: UNet compilation failed. Proceeding without it. Error: {e}")
        
        # Step 4: Performance Optimization - Check for and enable xformers if available.
        # This makes the attention mechanism faster and more memory-efficient.
        try:
            import xformers
            pipe.enable_xformers_memory_efficient_attention()
            print("xformers found and enabled for memory-efficient attention.")
        except ImportError:
            print("xformers not installed. For potential speed and memory improvements, consider `pip install xformers`.")

    except Exception as e:
        print(f"Fatal error loading the model: {e}")
        sys.exit(1)

    orig_steps = config['num_inference_steps']
    steps_list = [
        # max(1, math.ceil(orig_steps / 10)),
        # max(1, math.ceil(orig_steps / 2)),
        orig_steps
    ]
    
    res_list = [
        ("origres", config['width'], config['height']),
        # ("smallres", max(8, int(round(config['width'] / 10))), max(8, int(round(config['height'] / 10))))
    ]
    
    for steps in steps_list:
        for res_suffix, width, height in res_list:
            generate_single_image(pipe, config, width, height, steps, run_output_dir, res_suffix, logger)
    
    logger.log_footer()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images with Stable Diffusion XL.")
    parser.add_argument("-i", "--input", type=str, default="prompt_input.txt", help="Path to the configuration file.")
    parser.add_argument("-o", "--output_dir", type=str, default="output", help="Main directory for saving results.")
    args = parser.parse_args()
    
    main(args)
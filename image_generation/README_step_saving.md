# Intermediate Step Saving Feature

This feature allows you to save intermediate images at each denoising step during the Stable Diffusion generation process. This is useful for:

- Visualizing how the image evolves during generation
- Debugging generation issues
- Creating animations of the generation process
- Understanding the denoising process

## Configuration

Add these parameters to your configuration file:

```
save_intermediate_steps: true
save_every_n_steps: 2
```

### Parameters:

- `output_folder`: Name of the subfolder to create inside the main output directory (e.g., "sunset_mountains")
- `save_intermediate_steps`: Set to `true` to enable intermediate step saving, `false` to disable
- `save_every_n_steps`: Save an intermediate image every N steps (default: 1, meaning every step)

## Example Configuration

```
model_id: stabilityai/stable-diffusion-xl-base-1.0
prompt: a beautiful sunset over mountains, digital art
negative_prompt: low quality, blurry, distorted
width: 512
height: 512
num_inference_steps: 20
guidance_scale: 7.5
seed: 42
output_folder: sunset_mountains
save_intermediate_steps: true
save_every_n_steps: 2
```

## Output Files

When intermediate step saving is enabled, you'll get:

**Directory Structure:**
```
output/
└── sunset_mountains/
    ├── sunset_mountains_512x512_steps20_scale7.5_seed42_origres.png
    ├── sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_000.txt
    ├── sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_000.png
    ├── sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_002.txt
    ├── sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_002.png
    └── ... (more step files)
```

**Files:**
1. **Final image**: `sunset_mountains_512x512_steps20_scale7.5_seed42_origres.png`
2. **Step information files**: `sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_000.txt`, `sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_002.txt`, etc.
3. **Intermediate images**: `sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_000.png`, `sunset_mountains_512x512_steps20_scale7.5_seed42_origres_step_002.png`, etc.

## Usage

```bash
python generate_image.py -i input/step_saving_example.txt -o output
```

## Folder Organization

The script now creates a subfolder structure for better organization:

- **Main output directory**: `output/` (or whatever you specify with `-o`)
- **Configuration subfolder**: `output/sunset_mountains/` (based on `output_folder` parameter)
- **All files for this configuration**: Stored inside the subfolder

This means:
- Each configuration gets its own folder
- Multiple configurations can be run without file conflicts
- Better organization and easier file management
- All intermediate steps and final images are grouped together

## Notes

- Intermediate images are saved as PNG files
- Step information files contain the step number and timestep value
- If `save_every_n_steps` is set to 2, you'll get images at steps 0, 2, 4, 6, etc.
- The feature works for both original resolution and small resolution generations
- Intermediate images show the current state of the denoising process
- **Token Limit**: Prompts are automatically truncated to 77 tokens to fit CLIP model requirements
- **Callback Compatibility**: Uses the new `callback_on_step_end` parameter for compatibility with latest diffusers versions

## Creating Animations

You can use the intermediate images to create animations showing the generation process:

```bash
# Using ImageMagick (if installed)
convert -delay 100 -loop 0 output/*_step_*.png animation.gif

# Using FFmpeg (if installed)
ffmpeg -framerate 2 -i output/*_step_%03d.png -c:v libx264 -pix_fmt yuv420p animation.mp4
```

## Performance Considerations

- Saving intermediate steps will slow down generation slightly
- More frequent saving (lower `save_every_n_steps`) will create more files
- Consider disk space when using many steps or high resolution

import gradio as gr
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# --- CSS for Medical Look ---
custom_css = """
#sagittal-slider .range-input { accent-color: #ff4d4d !important; }
#coronal-slider .range-input { accent-color: #4dff4d !important; }
#axial-slider .range-input { accent-color: #4d4dff !important; }
.medical-header { text-align: center; padding: 1rem; border-bottom: 1px solid #ddd; }
.plot-container{
    min-height: 500px !important;
    width: 100% !important;
}
"""

# JavaScript to toggle the Gradio "dark" class manually
theme_js = """
(mode) => {
    if (mode === "Dark") {
        document.body.classList.add('dark');
    } else if (mode === "Light") {
        document.body.classList.remove('dark');
    } else {
        // System Default Logic
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
            document.body.classList.add('dark');
        } else {
            document.body.classList.remove('dark');
        }
    }
    return mode;
}
"""

# 1. Define the ITK-SNAP BraTS Colormap
# Index 0: Background (None)
# Index 1: Necrotic Core (Red)
# Index 2: Edema (Green)
# Index 3: (Unused in BraTS 21)
# Index 4: Enhancing Tumor (Yellow)
colors = ['none', '#ff0000', '#00ff00', 'none', '#0000ff']  # Transparent, Red, Green, Yellow, Blue
brats_cmap = ListedColormap(colors)

def load_data(image_file, mask_file):
    """Loads the uploaded files and prepares them for visualization."""
    if image_file is None:
        return None, None, [gr.update()]*3 # No image uploaded, return empty states and reset slider
    try:
        # Load image and force to standard orientation (RAS+)
        img_nii = nib.as_closest_canonical(nib.load(image_file.name))
        volume = img_nii.get_fdata()
        
        
        # Normalize to 0-1 for visualization
        volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume) + 1e-8)
        
        mask = nib.as_closest_canonical(nib.load(mask_file.name)).get_fdata() if mask_file is not None else np.zeros_like(volume)
        
        # Return volumes and update slider limits based on shape (X, Y, Z)
        return volume, mask, \
            gr.update(maximum=volume.shape[0]-1, value=volume.shape[0]//2), \
            gr.update(maximum=volume.shape[1]-1, value=volume.shape[1]//2), \
            gr.update(maximum=volume.shape[2]-1, value=volume.shape[2]//2)
            
    except Exception as e:
        print(f"Error:{e}")
        return None, None, [gr.update()]*3 # On error, return empty states and reset slider

def render_mpr(vol, mask, x, y, z, theme_mode):
    if vol is None: return None
    
    # Set background based on theme
    
    # Logic to handle "System" background color in Python
    # Since Python can't easily check the user's OS theme without JS,
    # we default to dark if System is chosen for safety, or keep it neutral.
    is_dark = theme_mode == "Dark" or theme_mode == "System" 
    bg_color = '#111111' if is_dark else '#ffffff'
    text_color = 'white' if is_dark else 'black'
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=bg_color)
    x, y, z = int(x), int(y), int(z)
    
    # Slicing and Crosshair mapping for each view
    views = [
        (np.rot90(vol[x, :, :]), np.rot90(mask[x, :, :]), f"Sagittal (X={x})", z, y),
        (np.rot90(vol[:, y, :]), np.rot90(mask[:, y, :]), f"Coronal (Y={y})", z, x),
        (np.rot90(vol[:, :, z]), np.rot90(mask[:, :, z]), f"Axial (Z={z})", y, x)
    ]

    for i , (v_live, m_slice, title, h_coord, v_coord) in enumerate(views):
        # 1. aspect='equal' ensures pixels aren't stretched
        axes[i].imshow(v_live, cmap='gray', aspect='equal')
        
        if np.any(m_slice):
            masked = np.ma.masked_where(m_slice == 0, m_slice)
            axes[i].imshow(masked, cmap=brats_cmap, alpha=0.5, vmin=0, vmax=4, interpolation='none')
            
        # 2. Add Crosshairs
        axes[i].axhline(h_coord, color='#00ffff', linewidth=0.8, alpha=0.6)
        axes[i].axvline(v_coord, color='#00ffff', linewidth=0.8, alpha=0.6)
        
        # 3. FORCE EQUAL FRAME SIZE
        # This makes the subplot box a square regardless of the image shape
        axes[i].set_box_aspect(1)
        
        # Formatting
        axes[i].set_title(title, color = text_color, fontsize = 12, fontweight='bold')
        axes[i].axis('off')
        
        # This is the secret sauce: force the physical box of the plot to be square
        axes[i].set_box_aspect(1)
        
        plt.tight_layout(pad=4.0)
    return fig


# --- GRADIO INTERFACE ---
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as interface:
    gr.HTML("<div class='medical-header'><h1>🧠 ITK-SNAP Web MPR Viewer</h1></div>")
    
    vol_state, mask_state = gr.State(), gr.State()
    
    with gr.Row():
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 📂 Data Input")
            img_in = gr.File(label="MRI Image")
            mask_in = gr.File(label="Segmentation Mask")
            load_btn = gr.Button("Load 3D Volume", variant="primary")
            
            # THEME SWITCHER
            theme_choice = gr.Radio(
                choices=["System", "Light", "Dark"], 
                value="System", 
                label="App Theme"
            )
            
            gr.Markdown("### 📍 Navigation")
            
            sl_x = gr.Slider(label="Sagittal (Left-Right)", elem_id="sagittal-slider")
            sl_y = gr.Slider(label="Coronal (Front-Back)", elem_id="coronal-slider")
            sl_z = gr.Slider(label="Axial (Top-Bottom)", elem_id="axial-slider")
            
        with gr.Column(scale=4):
            mpr_plot = gr.Plot()

    # Interactions
    load_btn.click(load_data, [img_in, mask_in], [vol_state, mask_state, sl_x, sl_y, sl_z])
    
    # This triggers the JavaScript theme toggle whenever the Radio changes
    theme_choice.change(None, inputs=[theme_choice], outputs=None, js=theme_js)
    
    # This updates the Matplotlib plot whenever any slider or theme changes
    controls = [vol_state, mask_state, sl_x, sl_y, sl_z, theme_choice]
    for c in [sl_x, sl_y, sl_z, theme_choice]:
        c.change(render_mpr, controls, mpr_plot)
    
    # Initial render after loading
    load_btn.click(render_mpr, [vol_state, mask_state, sl_x, sl_y, sl_z], mpr_plot)

interface.launch(share=True)
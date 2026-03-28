import gradio as gr
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import tempfile
import subprocess
import shutil
import os
import torch

def check_device():
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

os.environ["nnUNet_results"] = os.path.join(os.getcwd(), "nnUNet_results")
# --- CSS for Medical Look ---
custom_css = """
#sagittal-slider .range-input { accent-color: #ff4d4d !important; }
#coronal-slider .range-input { accent-color: #4dff4d !important; }
#axial-slider .range-input { accent-color: #4d4dff !important; }
#channel-slider .range-input { accent-color: #ffa500 !important; }
.medical-header { text-align: center; padding: 1rem; border-bottom: 1px solid #ddd; }
.plot-container{
    min-height: 800px !important; /* Đã tăng từ 500px lên 800px để chứa ảnh lớn */
    width: 100% !important;
}
"""

theme_js = """
(mode) => {
    if (mode === "Dark") {
        document.body.classList.add('dark');
    } else if (mode === "Light") {
        document.body.classList.remove('dark');
    } else {
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
            document.body.classList.add('dark');
        } else {
            document.body.classList.remove('dark');
        }
    }
    return mode;
}
"""

colors = ['none', '#ff0000', '#00ff00', 'none', '#0000ff']
brats_cmap = ListedColormap(colors)


def load_data(image_file, mask_file):
    if image_file is None:
        return None, None, gr.update(), gr.update(), gr.update(), gr.update(), "Vui lòng upload ảnh!"
    try:
        img_nii = nib.as_closest_canonical(nib.load(image_file.name))
        volume = img_nii.get_fdata()

        # Xử lý: Nếu ảnh là 3D (X, Y, Z), mở rộng thành 4D (X, Y, Z, 1) để đồng nhất logic
        if volume.ndim == 3:
            volume = np.expand_dims(volume, axis=-1)

        # Chuẩn hóa (Normalize) từng kênh riêng biệt về khoảng 0-1
        for c in range(volume.shape[3]):
            v_min, v_max = np.min(volume[..., c]), np.max(volume[..., c])
            volume[..., c] = (volume[..., c] - v_min) / (v_max - v_min + 1e-8)

        # Load mask
        if mask_file is not None:
            mask = nib.as_closest_canonical(nib.load(mask_file.name)).get_fdata()
        else:
            mask = np.zeros((volume.shape[0], volume.shape[1], volume.shape[2]))

        num_channels = volume.shape[3]

        return volume, mask, \
            gr.update(maximum=volume.shape[0] - 1, value=volume.shape[0] // 2), \
            gr.update(maximum=volume.shape[1] - 1, value=volume.shape[1] // 2), \
            gr.update(maximum=volume.shape[2] - 1, value=volume.shape[2] // 2), \
            gr.update(maximum=num_channels - 1, value=0), \
            f"Load dữ liệu thành công! Phát hiện {num_channels} kênh."
    except Exception as e:
        return None, None, gr.update(), gr.update(), gr.update(), gr.update(), f"Lỗi: {e}"


def run_nnunet_inference(image_file):
    if image_file is None:
        return None, None, gr.update(), gr.update(), gr.update(), gr.update(), "Lỗi: Vui lòng tải ảnh lên trước!"

    temp_dir = tempfile.mkdtemp()
    input_dir = os.path.join(temp_dir, "input")
    output_dir = os.path.join(temp_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    try:
        # 1. Đọc file NIfTI gốc
        img_nii = nib.as_closest_canonical(nib.load(image_file.name))
        volume = img_nii.get_fdata()
        affine = img_nii.affine
        header = img_nii.header

        # Nếu file là 3D, mở rộng thành 4D để code khỏi lỗi
        if volume.ndim == 3:
            volume = np.expand_dims(volume, axis=-1)

        num_channels = volume.shape[3]

        # 2. TÁCH FILE 4D THÀNH NHIỀU FILE 3D CHO nnU-Net
        for i in range(num_channels):
            vol_channel = volume[..., i]
            # Tạo NIfTI object cho từng kênh
            nii_channel = nib.Nifti1Image(vol_channel, affine, header)
            # Lưu theo chuẩn nnU-Net: case_0000.nii.gz, case_0001.nii.gz...
            channel_path = os.path.join(input_dir, f"case_{i:04d}.nii.gz")
            nib.save(nii_channel, channel_path)

            # ---------------------------------------------------------
            # CẤU HÌNH MODEL DỰA TRÊN THƯ MỤC CỦA BẠN
            DATASET_ID = "Dataset001_BrainTumour"  # Lấy chính xác tên folder
            MODEL_CONFIG = "3d_fullres"
            FOLD = "0"  # Giả định bạn đã train fold 0
            TRAINER = "nnUNetTrainer_5epochs"  # Tên custom trainer của bạn
            # ---------------------------------------------------------

            # 3. Chạy lệnh inference (Đã thêm cờ -tr)
            cmd = [
                "nnUNetv2_predict",
                "-i", input_dir,
                "-o", output_dir,
                "-d", DATASET_ID,
                "-tr", TRAINER, # <--- THÊM CỜ -tr ĐỂ DÙNG CUSTOM TRAINER
                "-c", MODEL_CONFIG,
                "-f", FOLD,
                "-chk", "checkpoint_best.pth",
                "-device", check_device()

            ]

        print(f"Đang chạy: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        # 4. Đọc Mask kết quả (Tên file output là case.nii.gz)
        output_mask_path = os.path.join(output_dir, "case.nii.gz")
        if not os.path.exists(output_mask_path):
            raise FileNotFoundError("Chạy xong nhưng không tìm thấy file mask đầu ra.")

        # Xử lý lại volume chuẩn hóa để hiển thị lên Gradio
        for c in range(num_channels):
            v_min, v_max = np.min(volume[..., c]), np.max(volume[..., c])
            volume[..., c] = (volume[..., c] - v_min) / (v_max - v_min + 1e-8)

        mask = nib.as_closest_canonical(nib.load(output_mask_path)).get_fdata()

        return volume, mask, \
            gr.update(maximum=volume.shape[0] - 1, value=volume.shape[0] // 2), \
            gr.update(maximum=volume.shape[1] - 1, value=volume.shape[1] // 2), \
            gr.update(maximum=volume.shape[2] - 1, value=volume.shape[2] // 2), \
            gr.update(maximum=num_channels - 1, value=0), \
            "Dự đoán nnU-Net thành công!"

    except subprocess.CalledProcessError:
        return None, None, gr.update(), gr.update(), gr.update(), gr.update(), "Lỗi chạy nnU-Net: Kiểm tra lại Dataset ID hoặc số kênh của mô hình."
    except Exception as e:
        return None, None, gr.update(), gr.update(), gr.update(), gr.update(), f"Lỗi hệ thống: {e}"
    finally:
        shutil.rmtree(temp_dir)


def render_mpr(vol, mask, x, y, z, c, theme_mode):
    if vol is None: return None

    is_dark = theme_mode == "Dark" or theme_mode == "System"
    bg_color = '#111111' if is_dark else '#ffffff'
    text_color = 'white' if is_dark else 'black'

    # ĐỔI LAYOUT: Lưới 2x2 thay vì 1x3, tăng figsize lên (16, 16) để ảnh to ra
    fig, axes = plt.subplots(2, 2, figsize=(16, 16), facecolor=bg_color)
    axes = axes.flatten()  # Trải phẳng mảng axes từ 2D thành 1D để dễ vòng lặp

    x, y, z, c = int(x), int(y), int(z), int(c)

    # Trích xuất riêng kênh c (channel) từ volume 4D để hiển thị
    vol_3d = vol[..., c]

    views = [
        (np.rot90(vol_3d[x, :, :]), np.rot90(mask[x, :, :]), f"Sagittal (X={x})", z, y),
        (np.rot90(vol_3d[:, y, :]), np.rot90(mask[:, y, :]), f"Coronal (Y={y})", z, x),
        (np.rot90(vol_3d[:, :, z]), np.rot90(mask[:, :, z]), f"Axial (Z={z})", y, x)
    ]

    for i, (v_live, m_slice, title, h_coord, v_coord) in enumerate(views):
        axes[i].imshow(v_live, cmap='gray', aspect='equal')

        if np.any(m_slice):
            masked = np.ma.masked_where(m_slice == 0, m_slice)
            axes[i].imshow(masked, cmap=brats_cmap, alpha=0.5, vmin=0, vmax=4, interpolation='none')

        axes[i].axhline(h_coord, color='#00ffff', linewidth=0.8, alpha=0.6)
        axes[i].axvline(v_coord, color='#00ffff', linewidth=0.8, alpha=0.6)
        axes[i].set_box_aspect(1)

        # Tăng fontsize của tiêu đề để cân xứng với ảnh to
        axes[i].set_title(title, color=text_color, fontsize=16, fontweight='bold')
        axes[i].axis('off')

    # Ẩn ô thứ 4 (góc dưới cùng bên phải) vì chúng ta chỉ có 3 ảnh
    axes[3].axis('off')

    plt.tight_layout(pad=3.0)
    return fig


# --- GRADIO INTERFACE ---
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as interface:
    gr.HTML("<div class='medical-header'><h1>🧠 ITK-SNAP Web Viewer (4-Channel Support)</h1></div>")

    vol_state, mask_state = gr.State(), gr.State()

    with gr.Row():
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 📂 Data Input")
            img_in = gr.File(label="MRI Image 4D (.nii.gz)")
            mask_in = gr.File(label="Segmentation Mask (Tùy chọn)")

            with gr.Row():
                load_btn = gr.Button("Tải Ảnh", variant="secondary")
                predict_btn = gr.Button("🤖 Dự đoán nnU-Net", variant="primary")

            status_text = gr.Textbox(label="Trạng thái", interactive=False)

            theme_choice = gr.Radio(
                choices=["System", "Light", "Dark"],
                value="System",
                label="App Theme"
            )

            gr.Markdown("### 📍 Navigation")
            sl_c = gr.Slider(label="Kênh (Channel / Modality)", minimum=0, maximum=3, step=1, value=0,
                             elem_id="channel-slider")
            sl_x = gr.Slider(label="Sagittal (Left-Right)", elem_id="sagittal-slider")
            sl_y = gr.Slider(label="Coronal (Front-Back)", elem_id="coronal-slider")
            sl_z = gr.Slider(label="Axial (Top-Bottom)", elem_id="axial-slider")

        with gr.Column(scale=4):
            mpr_plot = gr.Plot()

    # Luồng 1: Load ảnh
    load_btn.click(
        load_data,
        [img_in, mask_in],
        [vol_state, mask_state, sl_x, sl_y, sl_z, sl_c, status_text]
    ).then(
        render_mpr,
        [vol_state, mask_state, sl_x, sl_y, sl_z, sl_c, theme_choice],
        mpr_plot
    )

    # Luồng 2: Dự đoán bằng AI
    predict_btn.click(
        run_nnunet_inference,
        [img_in],
        [vol_state, mask_state, sl_x, sl_y, sl_z, sl_c, status_text]
    ).then(
        render_mpr,
        [vol_state, mask_state, sl_x, sl_y, sl_z, sl_c, theme_choice],
        mpr_plot
    )

    # Render lại khi có tương tác UI
    theme_choice.change(None, inputs=[theme_choice], outputs=None, js=theme_js)

    controls = [vol_state, mask_state, sl_x, sl_y, sl_z, sl_c, theme_choice]
    for control_element in [sl_x, sl_y, sl_z, sl_c, theme_choice]:
        control_element.change(render_mpr, controls, mpr_plot)

interface.launch(share=True)
"""
==========================================================================
 GUI SIMPLIFIED - SIMULATOR EFEK LENSA KAMERA
 Versi yang lebih ringan dan stabil
==========================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
import os
from PIL import Image, ImageTk
import threading
from project import (
    buat_scene_sintetis_v2, efek_focal_length, efek_depth_of_field,
    efek_distorsi, efek_vignette, efek_chromatic_aberration,
    _crop_depth, LENSA_PRESETS, generate_screenshots,
    generate_sample_data, generate_kalibrasi, SCREENSHOT_DIR, SAMPLE_DIR,
    KALIBRASI_DIR
)

class LensSimulatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulator Efek Lensa Kamera")
        self.root.geometry("1600x900")
        
        self.img = None
        self.depth = None
        self.current_result = None
        self.is_loading = False
        
        # Setup UI dulu
        self.setup_ui()
        
        # Load scene di background thread
        thread = threading.Thread(target=self.load_scene_async, daemon=True)
        thread.start()
    
    def load_scene_async(self):
        """Load scene dalam background thread."""
        try:
            self.root.after(0, lambda: self.status_label.config(
                text="Generating scene...", foreground="orange"))
            
            scene_path = os.path.join(SAMPLE_DIR, "scene_3d.png")
            depth_path = os.path.join(SAMPLE_DIR, "depth_map.npy")
            
            # Try load dari cache
            if os.path.exists(scene_path) and os.path.exists(depth_path):
                self.img = cv2.imread(scene_path)
                self.depth = np.load(depth_path)
                if self.img is None or self.depth is None:
                    raise Exception("Cache corrupted")
            else:
                # Generate scene baru
                self.img, self.depth = buat_scene_sintetis_v2()
                cv2.imwrite(scene_path, self.img)
                np.save(depth_path, self.depth)
            
            # Update UI
            self.root.after(0, self._on_scene_loaded)
            
        except Exception as e:
            self.root.after(0, lambda: self.status_label.config(
                text=f"Error: {str(e)}", foreground="red"))
    
    def _on_scene_loaded(self):
        """Callback setelah scene selesai loading."""
        self.status_label.config(text="Ready!", foreground="green")
        self.canvas.config(cursor="cross")
        self.update_preview()
    
    def setup_ui(self):
        """Setup tampilan GUI."""
        # Frame utama
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # --- LEFT PANEL: Controls ---
        left_frame = ttk.Frame(main_frame, width=320)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # Title
        title = ttk.Label(left_frame, text="Control Panel", 
                         font=("Arial", 14, "bold"))
        title.pack(pady=10)
        
        # Status label
        self.status_label = ttk.Label(left_frame, text="Loading scene...", 
                                     foreground="blue")
        self.status_label.pack(pady=5)
        
        # Preset buttons
        preset_frame = ttk.LabelFrame(left_frame, text="Preset Lensa", padding=10)
        preset_frame.pack(fill=tk.X, pady=5)
        
        for nama in LENSA_PRESETS.keys():
            btn = ttk.Button(preset_frame, text=nama,
                           command=lambda n=nama: self.apply_preset(n))
            btn.pack(fill=tk.X, pady=2)
        
        # Sliders frame dengan scrollbar
        slider_frame = ttk.LabelFrame(left_frame, text="Parameter Lensa", padding=0)
        slider_frame.pack(fill=tk.BOTH, expand=False, pady=5, padx=0)
        
        # Create canvas untuk scroll
        canvas = tk.Canvas(slider_frame, bg="white", highlightthickness=0, height=240)
        scrollbar = ttk.Scrollbar(slider_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas dan scrollbar
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bind mouse wheel untuk scroll
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        scrollable_frame.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Padding di dalam scrollable frame
        ttk.Frame(scrollable_frame, height=5).pack()  # Top padding
        
        # Helper function untuk membuat parameter slider
        def make_slider(parent, label, var_init, from_val, to_val, is_float=False):
            """Helper untuk membuat slider dengan label dan value display."""
            param_frame = ttk.Frame(parent)
            param_frame.pack(fill=tk.X, padx=10, pady=5)
            
            ttk.Label(param_frame, text=label, font=("Arial", 10)).pack(anchor=tk.W)
            
            if is_float:
                var = tk.DoubleVar(value=var_init)
            else:
                var = tk.IntVar(value=var_init)
            
            scale = ttk.Scale(param_frame, from_=from_val, to=to_val,
                             variable=var, orient=tk.HORIZONTAL,
                             command=lambda x: self.update_preview())
            scale.pack(fill=tk.X, pady=(3, 5))
            
            # Value label
            lbl = ttk.Label(param_frame, text=str(var_init), font=("Arial", 9), foreground="gray")
            lbl.pack(anchor=tk.W)
            
            return var, lbl
        
        # Focal length
        self.focal_var, self.focal_label = make_slider(
            scrollable_frame, "Focal Length (mm)", 50, 10, 200, False)
        
        # F-Stop  
        self.fstop_var, self.fstop_label = make_slider(
            scrollable_frame, "F-Stop", 5.6, 1.0, 22.0, True)
        
        # Distortion
        self.distort_var, self.distort_label = make_slider(
            scrollable_frame, "Distortion", 0.0, -0.5, 0.5, True)
        
        # Vignette
        self.vignette_var, self.vignette_label = make_slider(
            scrollable_frame, "Vignette Strength", 0.15, 0.0, 1.0, True)
        
        # Chromatic Aberration
        self.ca_var, self.ca_label = make_slider(
            scrollable_frame, "Chromatic Aberration", 0.5, 0.0, 15.0, True)
        
        # Focus Depth
        self.focus_var, self.focus_label = make_slider(
            scrollable_frame, "Focus Depth", 35.0, 1.0, 100.0, True)
        
        ttk.Frame(scrollable_frame, height=5).pack()  # Bottom padding
        
        # Action buttons
        action_frame = ttk.LabelFrame(left_frame, text="Action", padding=10)
        action_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(action_frame, text="Save Screenshot",
                  command=self.save_screenshot).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="Generate All Outputs",
                  command=self.generate_all).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="Reset to Original",
                  command=self.reset).pack(fill=tk.X, pady=2)
        
        # --- RIGHT PANEL: Preview ---
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Title
        title = ttk.Label(right_frame, text="Preview", 
                         font=("Arial", 14, "bold"))
        title.pack(pady=10)
        
        # Canvas untuk preview
        self.canvas = tk.Canvas(right_frame, bg="#cccccc", cursor="watch")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Display loading message
        self.canvas.create_text(self.canvas.winfo_width()//2, 
                               self.canvas.winfo_height()//2,
                               text="Loading scene...", 
                               font=("Arial", 16), fill="black")
        
        # Info label
        info_frame = ttk.Frame(right_frame)
        info_frame.pack(fill=tk.X, pady=10)
        self.info_label = ttk.Label(info_frame, text="Waiting for scene...", 
                                   justify=tk.LEFT)
        self.info_label.pack(anchor=tk.W)
    
    def update_labels(self):
        """Update label displaying current values."""
        focal = self.focal_var.get()
        self.focal_label.config(text=f"{focal} mm")
        
        fstop = self.fstop_var.get()
        self.fstop_label.config(text=f"f/{fstop:.1f}")
        
        distort = self.distort_var.get()
        self.distort_label.config(text=f"{distort:+.2f}")
        
        vignette = self.vignette_var.get()
        self.vignette_label.config(text=f"{vignette:.2f} ({vignette*100:.0f}%)")
        
        ca = self.ca_var.get()
        self.ca_label.config(text=f"{ca:.1f}")
        
        focus = self.focus_var.get()
        self.focus_label.config(text=f"{focus:.1f}")
    
    def update_preview(self):
        """Update preview image dengan parameter slider terbaru."""
        if self.img is None or self.depth is None:
            return
        
        self.update_labels()
        
        # Get slider values
        focal = self.focal_var.get()
        fstop = self.fstop_var.get()
        k1 = self.distort_var.get()
        vig = self.vignette_var.get()
        ca = self.ca_var.get()
        focus_d = self.focus_var.get()
        
        # Resize untuk preview
        pw, ph = 900, 600
        img = cv2.resize(self.img, (pw, ph))
        depth = cv2.resize(self.depth, (pw, ph))
        
        # Apply effects
        result = efek_focal_length(img, focal)
        d = _crop_depth(depth, focal)
        result = efek_depth_of_field(result, d, focus_d, fstop)
        
        if abs(k1) > 0.01:
            result = efek_distorsi(result, k1)
        if vig > 0.01:
            result = efek_vignette(result, vig)
        if ca > 0.05:
            result = efek_chromatic_aberration(result, ca)
        
        # Simpan untuk save nanti
        self.current_result = result.copy()
        
        # Convert untuk display
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(result_rgb)
        
        # Resize untuk fit di canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 50 and canvas_height > 50:
            img_pil = img_pil.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
        else:
            # Fallback ukuran default
            img_pil = img_pil.resize((900, 600), Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(img_pil)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width//2 if canvas_width > 50 else 450, 
                                  canvas_height//2 if canvas_height > 50 else 300, 
                                  image=photo, anchor=tk.CENTER)
        self.canvas.image = photo
        
        # Update info
        info_text = (f"f={focal}mm  f/{fstop:.1f}  k1={k1:+.2f}  "
                    f"Vignette={vig:.0%}  CA={ca:.1f}  Focus={focus_d:.0f}")
        self.info_label.config(text=info_text)
    
    def _do_update_preview(self):
        """Background thread untuk update preview (deprecated - not used)."""
        pass
    
    def _display_image(self, photo):
        """Deprecated method - not used anymore."""
        pass
    
    def apply_preset(self, preset_name):
        """Apply preset lensa."""
        if self.img is None or self.depth is None:
            messagebox.showwarning("Warning", "Scene masih loading, tunggu sebentar...")
            return
        
        if preset_name not in LENSA_PRESETS:
            return
        
        preset = LENSA_PRESETS[preset_name]
        
        self.focal_var.set(preset["focal"])
        self.fstop_var.set(preset["f_stop"])
        self.distort_var.set(preset["distorsi"])
        self.vignette_var.set(preset["vignette"])
        self.ca_var.set(preset["ca"])
        
        self.update_preview()
        messagebox.showinfo("Preset Applied", f"Preset '{preset_name}' diterapkan!")
    
    def reset(self):
        """Reset ke nilai default."""
        self.focal_var.set(50)
        self.fstop_var.set(5.6)
        self.distort_var.set(0.0)
        self.vignette_var.set(0.15)
        self.ca_var.set(0.5)
        self.focus_var.set(35.0)
        self.update_preview()
    
    def save_screenshot(self):
        """Save hasil preview saat ini."""
        if self.current_result is None:
            messagebox.showwarning("Warning", "Tidak ada preview untuk disimpan!")
            return
        
        file_path = filedialog.asksaveasfilename(
            initialdir=SCREENSHOT_DIR,
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.current_result)
            messagebox.showinfo("Success", f"Screenshot disimpan!\n{file_path}")
    
    def generate_all(self):
        """Generate semua output (screenshots, sample data, kalibrasi)."""
        if self.img is None or self.depth is None:
            messagebox.showwarning("Warning", "Scene masih loading, tunggu sebentar...")
            return
        
        def generate_thread():
            try:
                self.root.after(0, lambda: messagebox.showinfo("Generate", 
                    "Generating all outputs...\nIni mungkin memakan waktu beberapa menit."))
                
                generate_sample_data(self.img, self.depth)
                generate_screenshots(self.img, self.depth)
                generate_kalibrasi()
                
                self.root.after(0, lambda: messagebox.showinfo("Success", 
                    f"Semua output berhasil di-generate!\n\n"
                    f"Screenshots: {SCREENSHOT_DIR}\n"
                    f"Sample Data: {SAMPLE_DIR}\n"
                    f"Kalibrasi: {KALIBRASI_DIR}"))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Error: {str(e)}"))
        
        thread = threading.Thread(target=generate_thread, daemon=True)
        thread.start()


def main():
    root = tk.Tk()
    gui = LensSimulatorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

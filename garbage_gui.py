import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ===================== CONFIG ===================== #
MODEL_PATH = "garbage_detection_mobilenet.h5"
IMG_SIZE = (224, 224)

# Load model
model = load_model(MODEL_PATH)


# ===================== PREDICT FUNCTION ===================== #
def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = model.predict(img_array)
    score = prediction[0][0]

    label = "🚮 Garbage Detected" if score > 0.5 else "✅ Clean Area"
    confidence = score * 100 if score > 0.5 else (1 - score) * 100

    return label, confidence


# ===================== GUI SETUP ===================== #
window = tk.Tk()
window.title("♻️ Smart Garbage Detection System")
window.geometry("900x650")
window.config(bg="#eef3f9")


# ----------------- HEADER ----------------- #
header_label = tk.Label(
    window,
    text="♻️ Smart Garbage Detection System",
    bg="#1a73e8",
    fg="white",
    font=("Helvetica", 24, "bold"),
    pady=15
)
header_label.pack(fill="x")


# ----------------- IMAGE DISPLAY CARD ----------------- #
card_frame = tk.Frame(
    window,
    bg="white",
    bd=2,
    relief="groove"
)
card_frame.place(relx=0.5, rely=0.53, anchor="center", width=550, height=500)


# ----------------- CREATIVE PLACEHOLDER ----------------- #
placeholder_frame = tk.Frame(
    card_frame,
    bg="#f9fafb",
    width=420,
    height=260,
    highlightbackground="#bfc3c7",
    highlightthickness=2
)
placeholder_frame.pack(pady=15)
placeholder_frame.pack_propagate(False)

placeholder_label = tk.Label(
    placeholder_frame,
    text="📁 No Image Selected\n\nClick 'Choose Image' to upload",
    bg="#f9fafb",
    fg="#7a7a7a",
    font=("Helvetica", 14, "italic"),
    justify="center"
)
placeholder_label.pack(expand=True)

img_label = placeholder_label  # Will replace later


# ----------------- RESULT LABEL ----------------- #
result_label = tk.Label(
    card_frame,
    text="",
    bg="white",
    fg="#333",
    font=("Helvetica", 16, "bold")
)
result_label.pack(pady=10)


# ----------------- CONFIDENCE BAR ----------------- #
confidence_bar = tk.Canvas(card_frame, width=420, height=25, bg="#e0e0e0", highlightthickness=0)
confidence_bar.pack(pady=10)
bar_fill = confidence_bar.create_rectangle(0, 0, 0, 25, fill="#00b300")


# ----------------- IMAGE SELECT FUNCTION ----------------- #
def open_file():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")]
    )

    if file_path:
        img = Image.open(file_path)
        img = img.resize((420, 260))
        img_tk = ImageTk.PhotoImage(img)

        # Replace placeholder with actual image
        img_label.configure(image=img_tk, text="")
        img_label.image = img_tk

        # Run prediction
        label, confidence = predict_image(file_path)
        color = "red" if "Garbage" in label else "green"

        result_label.configure(
            text=f"{label}\nConfidence: {confidence:.2f}%",
            fg=color
        )

        confidence_bar.coords(bar_fill, 0, 0, confidence * 4, 25)
        confidence_bar.itemconfig(bar_fill, fill=color)


# ----------------- BUTTON ----------------- #
browse_btn = tk.Button(
    card_frame,
    text="🖼️ Choose Image",
    command=open_file,
    font=("Arial", 14, "bold"),
    bg="#1a73e8",
    fg="white",
    activebackground="#155bb5",
    activeforeground="white",
    relief="flat",
    bd=0,
    padx=25,
    pady=10,
    cursor="hand2"
)
browse_btn.pack(pady=10)


# ----------------- FOOTER ----------------- #
footer_label = tk.Label(
    window,
    text="Final Year Project 2025 | Dept. of Computer Engineering",
    bg="#1a73e8",
    fg="white",
    font=("Arial", 10, "italic"),
    pady=6
)
footer_label.pack(side="bottom", fill="x")


# ===================== START APP ===================== #
window.mainloop()

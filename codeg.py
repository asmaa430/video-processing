import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.ttk import Label, Button
import cv2
from PIL import Image, ImageTk
import threading
import os
import numpy as np
from scipy.fftpack import dct, idct
import pickle
import heapq
from collections import Counter
from PIL import Image, ImageTk

# Quantization Matrix
Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

class Node:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(data):
    frequency = Counter(data)
    heap = [Node(freq, sym) for sym, freq in frequency.items()]
    heapq.heapify(heap)

    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = Node(node1.freq + node2.freq, left=node1, right=node2)
        heapq.heappush(heap, merged)

    return heap[0] if heap else None

def generate_codes(node, prefix="", codebook={}):
    if node:
        if node.symbol is not None:
            codebook[node.symbol] = prefix
        generate_codes(node.left, prefix + "0", codebook)
        generate_codes(node.right, prefix + "1", codebook)
    return codebook

def huffman_encode(data):
    root = build_huffman_tree(data)
    codebook = generate_codes(root)
    encoded_data = ''.join(codebook[symbol] for symbol in data)
    return encoded_data, codebook

def zigzag_scan(block):
    zigzag = [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ]
    return block.flatten()[zigzag]

def run_length_encode(arr):
    encoded = []
    count = 1
    for i in range(1, len(arr)):
        if arr[i] == arr[i-1]:
            count += 1
        else:
            encoded.append((arr[i-1], count))
            count = 1
    encoded.append((arr[-1], count))
    return encoded

def process_i_frame(y_channel):
    height, width = y_channel.shape
    compressed_blocks = []
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            block = y_channel[y:y+8, x:x+8]
            if block.shape != (8, 8):
                padded_block = np.zeros((8, 8))
                padded_block[:block.shape[0], :block.shape[1]] = block
                block = padded_block
            block = block.astype(np.float32) - 128
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            quantized = np.round(dct_block / Q)
            zigzag = zigzag_scan(quantized)
            rle = run_length_encode(zigzag)
            compressed_blocks.append({'position': (y, x), 'rle_data': rle})
    return compressed_blocks

def extract_frames(video_path, output_dir, label):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(total_frames // 60, 1)
    frame_id = 0
    extracted = 0

    os.makedirs(output_dir, exist_ok=True)

    while cap.isOpened() and extracted < 60:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % interval == 0:
            frame = cv2.resize(frame, (256, 256))
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            y = yuv[:, :, 0]
            compressed = process_i_frame(y)
            with open(f"{output_dir}/frame_{extracted:03d}.pkl", "wb") as f:
                pickle.dump(compressed, f)
            cv2.imwrite(f"{output_dir}/frame_{extracted:03d}.jpg", yuv)
            extracted += 1
        frame_id += 1
    cap.release()
    label.config(text="✅ Compression completed.")

class VideoCompressorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Compression GUI")
        self.video_path = None
        self.video_capture = None
        self.playing = False

        self.label = Label(root, text="Load a video to start.")
        self.label.pack(pady=10)

        self.canvas = tk.Canvas(root, width=256, height=256)
        self.canvas.pack()

        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)

        Button(control_frame, text="Load Video", command=self.load_video).pack(side="left", padx=5)
        Button(control_frame, text="Compress I-frames", command=self.compress_iframes).pack(side="left", padx=5)
        Button(control_frame, text="Compress P-frames", command=self.compress_pframes).pack(side="left", padx=5)
        Button(control_frame, text="Entropy Coding", command=self.apply_entropy_coding).pack(side="left", padx=5)
        Button(control_frame, text="Form Bitstream", command=self.form_bitstream).pack(side="left", padx=5)
        Button(control_frame, text="Evaluate", command=self.evaluate_compression).pack(side="left", padx=5)
    
    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if path:
            self.video_path = path
            cap = cv2.VideoCapture(path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                frame = cv2.resize(frame, (256, 256))
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                self.photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
                self.label.config(text=f"Loaded: {os.path.basename(path)}")
            else:
                messagebox.showerror("Error", "Failed to load video frame.")
    def play_video(self):
        if not self.video_path:
            return

        if self.video_capture is None:
            self.video_capture = cv2.VideoCapture(self.video_path)
        
        self.playing = True
        self._play_frame()

    def _play_frame(self):
        if not self.playing or self.video_capture is None:
            return

        ret, frame = self.video_capture.read()
        if not ret:
            self.video_capture.release()
            self.video_capture = None
            self.playing = False
            return

        frame = cv2.resize(frame, (256, 256))
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image_tk = ImageTk.PhotoImage(image=image)

        self.original_video_canvas.create_image(0, 0, image=image_tk, anchor='nw')
        self.original_video_canvas.image = image_tk

        # schedule next frame after 33 ms (approx. 30 fps)
        self.root.after(33, self._play_frame)

    def compress_iframes(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please load a video first.")
            return
        threading.Thread(target=extract_frames, args=(self.video_path, "output_iframes", self.label)).start()

    def compress_pframes(self):
        self.label.config(text="Compressing P-frames (placeholder)...")

    def apply_entropy_coding(self):
        self.label.config(text="Applying Entropy Coding (placeholder)...")

    def form_bitstream(self):
        self.label.config(text="Forming Bitstream (placeholder)...")
    
    def evaluate_compression(self):
        self.label.config(text="Evaluating Compression (placeholder)...")

if __name__ == '__main__':
    root = tk.Tk()
    app = VideoCompressorApp(root)
    root.mainloop()

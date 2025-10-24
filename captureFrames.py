import cv2 
import os
import numpy as np
from scipy.fftpack import dct, idct
import pickle
import heapq
from collections import Counter

video_path = "./videos/come_back.mp4"
output_dir_yuv = "frames_yuv"
output_dir_compressed = "compressed_frames"
os.makedirs(output_dir_yuv, exist_ok=True)
os.makedirs(output_dir_compressed, exist_ok=True)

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
            compressed_blocks.append({
                'position': (y, x),
                'rle_data': rle,
                'original_shape': block.shape
            })
    return compressed_blocks

def block_matching(ref_frame, curr_frame, block_size=8, search_range=4):
    h, w = ref_frame.shape
    motion_vectors = []
    residuals = []

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            best_match = (0, 0)
            min_diff = float('inf')
            curr_block = curr_frame[y:y+block_size, x:x+block_size]
            if curr_block.shape != (block_size, block_size):
                continue

            for dy in range(-search_range, search_range + 1):
                for dx in range(-search_range, search_range + 1):
                    ref_y = y + dy
                    ref_x = x + dx
                    if (0 <= ref_y <= h - block_size) and (0 <= ref_x <= w - block_size):
                        ref_block = ref_frame[ref_y:ref_y+block_size, ref_x:ref_x+block_size]
                        diff = np.sum(np.abs(curr_block - ref_block))
                        if diff < min_diff:
                            min_diff = diff
                            best_match = (dy, dx)

            dy, dx = best_match
            ref_y = y + dy
            ref_x = x + dx
            predicted_block = ref_frame[ref_y:ref_y+block_size, ref_x:ref_x+block_size]
            residual = curr_block.astype(np.int16) - predicted_block.astype(np.int16)
            motion_vectors.append(((y, x), best_match))
            residuals.append(residual)

    return motion_vectors, residuals

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_interval = max(total_frames // 60, 1)

frame_id = 0
extracted = 0
prev_y_channel = None

while cap.isOpened() and extracted < 60:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % frame_interval == 0:
        frame = cv2.resize(frame, (256, 256))
        yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        y_channel = yuv_frame[:, :, 0]

        if extracted % 10 == 0:
            frame_type = "I"
            compressed_data = process_i_frame(y_channel)
            compressed_path = os.path.join(output_dir_compressed, f"frame_{extracted:03d}_I_compressed.pkl")
            with open(compressed_path, 'wb') as f:
                pickle.dump(compressed_data, f)
            prev_y_channel = y_channel
        else:
            frame_type = "P"
            if prev_y_channel is not None:
                motion_vectors, residuals = block_matching(prev_y_channel, y_channel, block_size=8, search_range=2)


                flat_residuals = [int(val) for block in residuals for row in block for val in row]
                flat_vectors = [item for _, (dy, dx) in motion_vectors for item in (dy, dx)]

                encoded_residuals, residual_codebook = huffman_encode(flat_residuals)
                encoded_vectors, vector_codebook = huffman_encode(flat_vectors)

                p_frame_data = {
                    'motion_vectors': encoded_vectors,
                    'residuals': encoded_residuals,
                    'vector_codebook': vector_codebook,
                    'residual_codebook': residual_codebook
                }

                compressed_path = os.path.join(output_dir_compressed, f"frame_{extracted:03d}_P_compressed.pkl")
                with open(compressed_path, 'wb') as f:
                    pickle.dump(p_frame_data, f)

        save_path = os.path.join(output_dir_yuv, f"frame_{extracted:03d}_{frame_type}.jpg")
        cv2.imwrite(save_path, yuv_frame)
        extracted += 1

    frame_id += 1

cap.release()

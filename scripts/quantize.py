from safetensors import safe_open

model_path = "public/models/gpt2/model.safetensors"

f = safe_open(model_path, framework="numpy")

print(f.keys())

tensor = f.get_tensor("h.0.attn.c_attn.weight")
print(tensor.shape, tensor.dtype)

def should_quantize(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    if "wte" in name or "wpe" in name:
        return False
    if "ln_" in name or "ln_f" in name:
        return False
    return True

import numpy as np

BLOCK_SIZE = 128

def quantize_tensor(data: np.ndarray) -> dict:
    flat = data.flatten().astype(np.float32)
    print(f"    quantize: size={len(flat)}")
    
    remainder = len(flat) % BLOCK_SIZE
    if remainder != 0:
        flat = np.pad(flat, (0, BLOCK_SIZE - remainder))
        
    n_blocks = len(flat) // BLOCK_SIZE
    
    scales = np.zeros(n_blocks, dtype=np.float32)
    zero_points = np.zeros(n_blocks, dtype=np.uint32)
    quantized = np.zeros(len(flat), dtype=np.uint8)
    
    print(f"    len(flat)={len(flat)}, n_blocks={n_blocks}, remainder={remainder}")
    for b in range(n_blocks):
        block = flat[b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE]
        x_min = block.min()
        x_max = block.max()
        
        if x_max == x_min:
            scale = 1.0
            zp = 0
        else: 
            scale = (x_max - x_min) / 15.0
            zp = int(round(-x_min / scale))
            zp = max(0, min(15, zp))
            
        scales[b] = scale
        zero_points[b] = zp
        
        q = np.round(block / scale) + zp
        q = np.clip(q, 0, 15).astype(np.uint8)
        quantized[b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE] = q
        
    return {
        "scales": scales,
        "zero_points": zero_points,
        "quantized": quantized,
        "n_blocks": n_blocks,
        "original_size": data.size,
    }
    
def pack_int4(quantized: np.ndarray) -> np.ndarray:
    assert len(quantized) % 8 == 0
    
    packed = np.zeros(len(quantized) // 8, dtype=np.uint32)
    for i in range(8):
        packed |= quantized[i::8].astype(np.uint32) << (i * 4)
    return packed    

import json
import struct

def save_quantized(output_path, tensors_info, data_chunks):
    header = {}
    offset = 0
    
    for name, info in tensors_info.items():
        chunk = data_chunks[name]
        header[name] = {
            **info,
            "data_offsets": [offset, offset + len(chunk)],
        }
        offset += len(chunk)
    
    header_json = json.dumps(header).encode("utf-8")
    header_size = len(header_json)
    
    with open(output_path, "wb") as f:
        f.write(struct.pack("<Q", header_size))
        f.write(header_json)
        for name in tensors_info:
            f.write(data_chunks[name])
            
def make_q4_chunk(qinfo: dict) -> bytes:
    packed = pack_int4(qinfo["quantized"])
    return (
        qinfo["scales"].tobytes()
        + qinfo["zero_points"].tobytes()
        + packed.tobytes()
    )
    
def make_f32_chunk(tensor: np.ndarray) -> bytes:
    return tensor.astype(np.float32).flatten().tobytes()

def main():
    import sys
    model_name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
    model_path = f"public/models/{model_name}/model.safetensors"
    output_path = f"public/models/{model_name}/model_q4.bin"
    print(f"Model: {model_name}")
    print(f"Input: {model_path}")
    print(f"Output: {output_path}")
    
    f = safe_open(model_path, framework="numpy")
    
    tensors_info = {}
    data_chunks = {}
    
    for name in f.keys():
        tensor = f.get_tensor(name)
        
        if should_quantize(name):
            qinfo = quantize_tensor(tensor)
            tensors_info[name] = {
                "dtype": "q4",
                "shape": list(tensor.shape),
                "n_blocks": qinfo["n_blocks"],
                "original_size": qinfo["original_size"],
            }
            data_chunks[name] = make_q4_chunk(qinfo)
            print(f"    Q4: {name} {tensor.shape} -> {len(data_chunks[name])} bytes")
        else:
            tensors_info[name] = {
                "dtype": "f32",
                "shape": list(tensor.shape),
            }
            data_chunks[name] = make_f32_chunk(tensor)
            print(f"    F32: {name} {tensor.shape} -> {len(data_chunks[name])} bytes")
            
    save_quantized(output_path, tensors_info, data_chunks)
    
    import os
    original_size = os.path.getsize(model_path)
    quantized_size = os.path.getsize(output_path)
    print(f"Original size: {original_size} bytes")
    print(f"Quantized size: {quantized_size} bytes")
    print(f"Compression ratio: {original_size / quantized_size:.1f}x")
    
main()
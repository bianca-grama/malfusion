#!/usr/bin/env python3
import math
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pefile

from config import get_config
from preprocessing.rename_unpacked import rename_unpacked

file_op_lock = threading.Lock()


def calculate_entropy(data):
    if len(data) == 0:
        return 0.0
    frequency = {}
    for byte in data:
        frequency[byte] = frequency.get(byte, 0) + 1
    entropy = 0.0
    for count in frequency.values():
        p_x = count / len(data)
        entropy -= p_x * math.log2(p_x)
    return entropy


def check_entropy(file_path):
    try:
        pe = pefile.PE(file_path)
    except Exception as e:
        print(f'[ERROR] Could not load PE file {file_path}: {e}')
        return False, []
    suspicious_sections = []
    for section in pe.sections:
        ent = section.get_entropy()
        sec_name = section.Name.decode('utf-8', errors='ignore').strip().replace('\x00', '')
        print(f"[ENTROPY] Section: {sec_name} - Entropy: {ent:.2f}")
        if ent > 7.0:
            suspicious_sections.append((sec_name, ent))
    return (True, suspicious_sections) if suspicious_sections else (False, [])


def check_upx_signature(file_path):
    try:
        with open(file_path, "rb") as f:
            data = f.read()
            if b"UPX!" in data:
                print("[SIGNATURE] UPX signature found!")
                return True
    except Exception as e:
        print(f"[ERROR] Could not read file {file_path}: {e}")
    return False


def check_minimal_imports(file_path):
    try:
        pe = pefile.PE(file_path)
    except Exception as e:
        print(f"[ERROR] Could not load PE file {file_path}: {e}")
        return False, 0
    import_count = 0
    if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            if entry.imports:
                import_count += len(entry.imports)
    print(f"[IMPORTS] Total number of imports: {import_count}")
    if import_count < 3:
        print("[IMPORTS] Very few imports: possibly packed!")
        return True, import_count
    return False, import_count


def is_packed_advanced(file_path):
    packed_entropy, entropy_details = check_entropy(file_path)
    packed_upx = check_upx_signature(file_path)
    packed_imports, import_count = check_minimal_imports(file_path)
    results = {
        "entropy": packed_entropy,
        "upx_signature": packed_upx,
        "minimal_imports": packed_imports
    }
    details = {
        "entropy_details": entropy_details,
        "import_count": import_count
    }
    if packed_entropy or packed_upx or packed_imports:
        return True, results, details
    return False, results, details

def run_upx_unpack(input_path, output_path):
    cmd = ["upx", "-d", input_path, "-o", output_path]
    print(f"[UPX] Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            print(f"[UPX] Unpacking successful: {input_path} -> {output_path}")
            return True
        else:
            print(f"[UPX] Error during unpacking: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("[UPX] Execution timeout expired.")
        return False
    except Exception as e:
        print(f"[UPX] Exception during execution: {e}")
        return False


def run_unipacker_unpack(input_path, output_path):
    destination = os.path.dirname(output_path)
    cmd = ["unipacker", "-d", destination, input_path]
    print(f"[Unipacker] Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            print(f"[Unipacker] Unpacking successful: {input_path} -> {destination}")
            return True
        else:
            print(f"[Unipacker] Error during unpacking: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("[Unipacker] Execution timeout expired.")
        return False
    except Exception as e:
        print(f"[Unipacker] Exception during execution: {e}")
        return False


def get_file_architecture(file_path):
    try:
        pe = pefile.PE(file_path)
        if hex(pe.FILE_HEADER.Machine) == "0x8664":
            return "x64"
        else:
            return "x86"
    except Exception as e:
        print(f"[ERROR] Could not determine architecture for {file_path}: {e}")
        return "unknown"


def process_sample(file_path, output_dir, max_file_size):
    base_name = os.path.basename(file_path)
    file_size = os.path.getsize(file_path)
    if file_size > max_file_size:
        print(f"[INFO] {base_name} is too large (>{max_file_size / (1024*1024):.0f}MB). Skipping processing.")
        return None

    arch = get_file_architecture(file_path)
    if arch == "x64":
        out_dir = os.path.join(output_dir, "x64")
    elif arch == "x86":
        out_dir = os.path.join(output_dir, "x86")
    else:
        out_dir = os.path.join(output_dir, "unknown")
        return None

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    output_path = os.path.join(out_dir, base_name)
    with file_op_lock:
        if os.path.exists(output_path):
            print(f"[INFO] {base_name} already processed. Skipping.")
            return output_path

    print("\n==============================")
    print(f"Processing file: {file_path}")
    packed, methods, details = is_packed_advanced(file_path)
    print(f"[DETECTION] Results: {methods}")
    print(f"[DETECTION] Details: {details}")

    # If file does not appear to be packed, copy original
    if not packed:
        print("[INFO] File does not appear to be packed. Copying original.")
        with file_op_lock:
            shutil.copy2(file_path, output_path)
        return output_path

    # Try unpacking with UPX
    if methods.get("upx_signature"):
        print("[ACTION] UPX detected. Attempting unpacking with UPX.")
        if run_upx_unpack(file_path, output_path):
            # After unpacking, check again if file was unpacked
            repacked, _, _ = is_packed_advanced(output_path)
            if not repacked:
                return output_path
            else:
                print(f"[INFO] {base_name} is still packed after UPX.")

    # Try unpacking with Unipacker
    print("[ACTION] Attempting unpacking with Unipacker.")
    if run_unipacker_unpack(file_path, output_path):
        repacked, _, _ = is_packed_advanced(output_path)
        if not repacked:
            return output_path
        else:
            print(f"[INFO] {base_name} is still packed after Unipacker.")

    # If neither succeeds, skip the file
    print(f"[ACTION] Unpacking failed for {base_name}. File will not be copied.")
    return None


def process_files_chunk(file_list, output_dir, max_file_size, start_index):
    results = []
    local_count = 0
    total_chunk = len(file_list)
    for file_path in file_list:
        result = process_sample(file_path, output_dir, max_file_size)
        if result is not None:
            results.append(result)
        local_count += 1
        if local_count % 10 == 0 or local_count == total_chunk:
            print(f"[Chunk starting at {start_index}] Processed {local_count}/{total_chunk} files.")
    return results


def process_directory(directory, output_dir, max_file_size, max_workers=16):
    print(f"[INFO] Processing directory: {directory}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    files_to_process = []
    for root, dirs, files in os.walk(directory):
        for f in files:
            file_path = os.path.join(root, f)
            files_to_process.append(file_path)

    total_files = len(files_to_process)
    print(f"[INFO] Total number of files to process: {total_files}")

    chunk_size = (total_files + max_workers - 1) // max_workers
    chunks = [files_to_process[i:i + chunk_size] for i in range(0, total_files, chunk_size)]

    processed_count = 0
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i, chunk in enumerate(chunks):
            future = executor.submit(process_files_chunk, chunk, output_dir, max_file_size, i * chunk_size)
            futures[future] = len(chunk)
        for future in as_completed(futures):
            chunk_results = future.result()
            results.extend(chunk_results)
            processed_count += futures[future]
            if processed_count % 100 == 0 or processed_count == total_files:
                print(f"[INFO] Processed {processed_count}/{total_files} files.")
    return results


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from config import get_config
    
    parser = argparse.ArgumentParser(description="Unpack malware samples")
    parser.add_argument(
        "--samples-dir",
        type=str,
        help="Directory containing samples to unpack"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to save unpacked samples"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of worker threads"
    )
    
    args = parser.parse_args()
    cfg = get_config()
    
    if args.samples_dir:
        samples_directory = Path(args.samples_dir)
    else:
        samples_dir = cfg.get_path("paths.samples_dir", Path("samples"))
        packed_subdir = cfg.get("paths.samples_subdirs.packed", "flexo-samples-44")
        samples_directory = samples_dir / packed_subdir
    
    if args.output_dir:
        output_directory = Path(args.output_dir)
    else:
        samples_dir = cfg.get_path("paths.samples_dir", Path("samples"))
        unpacked_subdir = cfg.get("paths.samples_subdirs.unpacked", "unpacked-flexo-samples-44")
        output_directory = samples_dir / unpacked_subdir
    
    output_directory.mkdir(parents=True, exist_ok=True)
    
    max_file_size_bytes = cfg.get("preprocessing.max_file_size_bytes", 10 * 1024 * 1024)
    
    process_directory(str(samples_directory), str(output_directory), max_file_size_bytes, max_workers=args.max_workers)
    rename_unpacked(str(output_directory))

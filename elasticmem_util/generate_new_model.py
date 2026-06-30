# 创建一个，ffn按照频率排序，然后，预测器以量化形式存储的形式
import argparse
import numpy as np
import torch
import re
import sys
import struct
from pathlib import Path
import copy
import os
import json
import sys
from typing import Any
from enum import IntEnum
from gguf.constants import Keys
import numpy as np
import numpy.typing as npt
import pickle
# 确保从正确的路径导入
from gguf.gguf_reader import GGUFReader
from gguf.gguf_writer import GGUFWriter
from gguf.constants import GGMLQuantizationType

ffn_suffixes = ["ffn_up.weight", "ffn_gate.weight", "ffn_down_t.weight"]

def get_freqs(
    activation_path: str, 
    layer_count: int
):
    freqs = [] 
    for i in range(layer_count):
        pt_file = Path(activation_path) / f"activation_{i}.pt"
        if not pt_file.exists():
            raise FileNotFoundError(f"Activation file not found: {pt_file}")
        
        # 加载频率张量
        freqs_tensor = torch.load(pt_file)
        sorted_indices_tensor = torch.argsort(freqs_tensor, descending=True)
        sorted_freqs = freqs_tensor[sorted_indices_tensor]
        sorted_freqs_list = sorted_freqs.tolist()
        freqs.extend(sorted_freqs_list)

    return freqs

def prepare_metadata_and_permutations(activation_path: str, layer_count: int):
    """
    一次性从激活文件中计算所有需要的数据。
    """
    print("🚀 Step 1: Preparing all metadata and permutation indices from activation files...")
    
    all_freqs = {}
    per_layer_permutations = {}
    sort_pos_to_origin_pos_list = []
    origin_pos_to_sort_pos_list = []

    for i in range(layer_count):
        pt_file = Path(activation_path) / f"activation_{i}.pt"
        if not pt_file.exists():
            raise FileNotFoundError(f"Activation file not found: {pt_file}")
        
        freqs_tensor = torch.load(pt_file)
        
        for j, v in enumerate(freqs_tensor.tolist()):
            all_freqs[(i, j)] = v
        
        sorted_indices = torch.argsort(freqs_tensor, descending=True).tolist()
        per_layer_permutations[i] = np.array(sorted_indices)

        ffn_dim = len(sorted_indices)
        sort_pos_to_origin = {sorted_pos: origin_pos for sorted_pos, origin_pos in enumerate(sorted_indices)}
        origin_pos_to_sort = {origin_pos: sorted_pos for sorted_pos, origin_pos in sort_pos_to_origin.items()}
        
        for k in range(ffn_dim):
            sort_pos_to_origin_pos_list.append(sort_pos_to_origin.get(k, 0))
            origin_pos_to_sort_pos_list.append(origin_pos_to_sort.get(k, 0))

    sorted_all_freqs = sorted(all_freqs.items(), key=lambda item: item[1], reverse=True)
    
    print(" -> All data prepared successfully.\n")
    
    return sorted_all_freqs, sort_pos_to_origin_pos_list, origin_pos_to_sort_pos_list, per_layer_permutations


def write_meta_file(
    output_path: str,
    freq_list: list
):
    """
    将计算好的元数据写入一个新的 GGUF 文件，并用自定义魔数覆盖文件头。
    """
    print(f"📄 Step 3: Writing metadata to '{output_path}'...")
    gguf_out = GGUFWriter(output_path, "generic.gpu_index")
    if max(freq_list) < 1:
        freq_list = [f * 400000 for f in freq_list]
    seq_array = np.array(freq_list, dtype=np.int32)
    
    gguf_out.add_tensor(
        "blk.seq_neurons",
        seq_array,
        raw_shape=seq_array.shape[::-1],
        raw_dtype=GGMLQuantizationType.I32
    )

    
    gguf_out.write_header_to_file()
    gguf_out.write_kv_data_to_file()
    gguf_out.write_tensors_to_file()
    gguf_out.close()
    
    # 按照您的要求，在文件写入完成后，用自定义魔数覆盖文件头
    try:
        with open(output_path, "r+b") as fout:
            POWERINFER_MAGIC = int.from_bytes(b"PWRI", "little")
            fout.seek(0)
            fout.write(struct.pack("<I", POWERINFER_MAGIC))
            fout.write(struct.pack("<I", 3))
        print(f" -> Custom header 'PWRI' written to '{output_path}'.")
    except Exception as e:
        print(f"    [ERROR] Failed to write custom header: {e}", file=sys.stderr)
        
    print(f" -> Metadata file saved successfully.\n")

def add_not_modified_tensors(tensors_a, writer: GGUFWriter, has_prcessed_tensors):
    for tensor_name, source_tensor in tensors_a.items():
        if tensor_name in has_prcessed_tensors:
            continue
        copy_tensor = copy.deepcopy(source_tensor)
        writer.add_tensor(copy_tensor.name, copy_tensor.data, copy_tensor.shape[::-1], copy_tensor.tensor_type)
        has_prcessed_tensors.add(tensor_name)


def add_ffn_modified_tensors(tensors_a, writer: GGUFWriter, permutations, has_prcessed_tensors):
    permuted_count = 0
    for tensor_name, source_tensor in tensors_a.items():
        for suffix in ffn_suffixes:
            if suffix in tensor_name:
                copy_tensor = copy.deepcopy(source_tensor)
                tensor_name = copy_tensor.name
                match = re.search(r'\.(\d+)\.', tensor_name)
                layer_idx = int(match.group(1))
                if layer_idx not in permutations:
                    continue
                
                print(f"  - Processing Layer {layer_idx}: {tensor_name}")
                permutation_indices = permutations[layer_idx]
                
                num_rows_physical = len(permutation_indices)
                if source_tensor.data.size % num_rows_physical != 0:
                    print(f" [ERROR] Tensor size mismatch. Skipping.", file=sys.stderr)
                    continue
                
                num_cols_physical = source_tensor.data.size // num_rows_physical
                
                physical_matrix = copy_tensor.data.reshape(num_rows_physical, num_cols_physical)
                permuted_matrix = physical_matrix[permutation_indices]
                copy_tensor.data[:] = permuted_matrix.flatten()
                writer.add_tensor(copy_tensor.name, copy_tensor.data, copy_tensor.shape[::-1], copy_tensor.tensor_type)
                permuted_count += 1
                has_prcessed_tensors.add(tensor_name)
    print(f"Total {permuted_count} tensors permuted.")

def add_fc2(tensors_a, writer: GGUFWriter, permutations, has_prcessed_tensors):
    permuted_count = 0
    predictor_fcs = ["fc2"]
    for tensor_name, source_tensor in tensors_a.items():
        for suffix in predictor_fcs:
            if suffix in tensor_name and tensor_name not in has_prcessed_tensors:
                copy_tensor = copy.deepcopy(source_tensor)
                tensor_name = copy_tensor.name
                match = re.search(r'\.(\d+)\.', tensor_name)
                layer_idx = int(match.group(1))
                if layer_idx not in permutations:
                    continue
                
                print(f"  - Processing Layer {layer_idx}: {tensor_name}")
                permutation_indices = permutations[layer_idx]
                
                num_rows_physical = len(permutation_indices)
                if source_tensor.data.size % num_rows_physical != 0:
                    print(f" [ERROR] Tensor size mismatch. Skipping.", file=sys.stderr)
                    continue
                
                num_cols_physical = source_tensor.data.size // num_rows_physical
                
                physical_matrix = copy_tensor.data.reshape(num_rows_physical, num_cols_physical)
                permuted_matrix = physical_matrix[permutation_indices]
                copy_tensor.data[:] = permuted_matrix.flatten()
                writer.add_tensor(copy_tensor.name, copy_tensor.data, copy_tensor.shape[::-1], copy_tensor.tensor_type)
                permuted_count += 1
                has_prcessed_tensors.add(tensor_name)
    print(f"Total {permuted_count} fc2 tensors permuted.")

def add_quantized_modified_tensors_for_4_bits(
    writer: GGUFWriter, 
    quantized_path: str, 
    has_prcessed_tensors
):
    json_filepath = f"{quantized_path}.json"
    bin_filepath = f"{quantized_path}.bin"

    if not os.path.exists(json_filepath):
        return

    print(f"正在从 {json_filepath} 和 {bin_filepath} 加载量化参数...")
    with open(json_filepath, 'r') as f:
        metadata = json.load(f)

    handled_by_metadata = set()
    quantized_weight_count = 0

    with open(bin_filepath, 'rb') as f_bin:
        # --- 步骤 1: 以元数据为中心，处理所有量化和新增的张量 ---
        # print("\n--- 步骤 1: 处理元数据中定义的张量 ---")
        
        # 优先处理完整的“权重块”（weight + scale + zero_point）
        for name, meta in metadata.items():
            if name in handled_by_metadata:
                continue

            # 以权重张量为入口，处理整个量化块
            if name.endswith('.weight') and meta.get('dtype') in ['int4', 'int2', 'int8']:
                # print(f"-> 发现量化权重块: '{name}'")
                base_name = name.rsplit('.weight', 1)[0]
                scale_name = f"{base_name}.scale"
                zp_name = f"{base_name}.zero_point"

                if scale_name not in metadata or zp_name not in metadata:
                    print(f"  警告: 找不到 '{name}' 对应的 scale 或 zero_point，跳过此块。")
                    continue
                
                # 添加 Scale
                scale_meta = metadata[scale_name]
                f_bin.seek(scale_meta['offset'])
                scale_tensor = np.frombuffer(f_bin.read(scale_meta['n_bytes']), dtype=np.float32)
                writer.add_tensor(scale_name, scale_tensor, scale_tensor.shape[::-1], GGMLQuantizationType.F32)
                has_prcessed_tensors.add(scale_name)

                # 添加 Zero Point
                zp_meta = metadata[zp_name]
                f_bin.seek(zp_meta['offset'])
                zp_tensor = np.frombuffer(f_bin.read(zp_meta['n_bytes']), dtype=np.int32).astype(np.float32)
                writer.add_tensor(zp_name, zp_tensor, zp_tensor.shape[::-1], GGMLQuantizationType.F32)
                has_prcessed_tensors.add(zp_name)

                # 添加量化权重
                f_bin.seek(meta['offset'])
                quantized_weight_tensor = np.frombuffer(f_bin.read(meta['n_bytes']), dtype=np.uint8)
                writer.add_tensor(name, quantized_weight_tensor, raw_shape=meta['shape'], raw_dtype=GGMLQuantizationType.Q4_0)
                has_prcessed_tensors.add(name)
                
                print(f"  成功添加: '{name}', '{scale_name}', '{zp_name}'")
                handled_by_metadata.update([name, scale_name, zp_name])
                quantized_weight_count += 1
    

def add_quantized_modified_tensors_for_2_bits(
    writer: GGUFWriter, 
    quantized_path: str, 
    has_prcessed_tensors
):
    json_filepath = f"{quantized_path}.json"
    bin_filepath = f"{quantized_path}.bin"

    if not os.path.exists(json_filepath):
        return

    print(f"正在从 {json_filepath} 和 {bin_filepath} 加载量化参数...")
    with open(json_filepath, 'r') as f:
        metadata = json.load(f)

    handled_by_metadata = set()
    quantized_weight_count = 0

    with open(bin_filepath, 'rb') as f_bin:
        # --- 步骤 1: 以元数据为中心，处理所有量化和新增的张量 ---
        # print("\n--- 步骤 1: 处理元数据中定义的张量 ---")
        
        # 优先处理完整的“权重块”（weight + scale + zero_point）
        for name, meta in metadata.items():
            if name in handled_by_metadata:
                continue

            # 以权重张量为入口，处理整个量化块
            if name.endswith('.weight') and meta.get('dtype') in ['int4', 'int2', 'int8']:
                # print(f"-> 发现量化权重块: '{name}'")
                base_name = name.rsplit('.weight', 1)[0]
                scale_name = f"{base_name}.scale"
                zp_name = f"{base_name}.zero_point"

                if scale_name not in metadata or zp_name not in metadata:
                    print(f"  警告: 找不到 '{name}' 对应的 scale 或 zero_point，跳过此块。")
                    continue
                
                # 添加 Scale
                scale_meta = metadata[scale_name]
                f_bin.seek(scale_meta['offset'])
                scale_tensor = np.frombuffer(f_bin.read(scale_meta['n_bytes']), dtype=np.float32)
                writer.add_tensor(scale_name, scale_tensor, scale_meta['shape'], GGMLQuantizationType.F32)
                has_prcessed_tensors.add(scale_name)

                # 添加 Zero Point
                zp_meta = metadata[zp_name]
                f_bin.seek(zp_meta['offset'])
                zp_tensor = np.frombuffer(f_bin.read(zp_meta['n_bytes']), dtype=np.int32).astype(np.float32)
                writer.add_tensor(zp_name, zp_tensor, zp_tensor.shape[::-1], GGMLQuantizationType.F32)
                has_prcessed_tensors.add(zp_name)

                # 添加量化权重
                f_bin.seek(meta['offset'])
                quantized_weight_tensor = np.frombuffer(f_bin.read(meta['n_bytes']), dtype=np.uint8)
                writer.add_tensor(name, quantized_weight_tensor, raw_shape=meta['shape'], raw_dtype=GGMLQuantizationType.Q4_0)
                has_prcessed_tensors.add(name)
                
                print(f"  成功添加: '{name}', '{scale_name}', '{zp_name}'")
                handled_by_metadata.update([name, scale_name, zp_name])
                quantized_weight_count += 1

class GGUFValueType(IntEnum):
    UINT8   = 0
    INT8    = 1
    UINT16  = 2
    INT16   = 3
    UINT32  = 4
    INT32   = 5
    FLOAT32 = 6
    BOOL    = 7
    STRING  = 8
    ARRAY   = 9
    UINT64  = 10
    INT64   = 11
    FLOAT64 = 12




def check_version(version):
    if version == 1 or version == 2 or version == 3:
        return True
    else:
        return False

def data_get(
    data, offset: int, dtype: npt.DTypeLike, count: int = 1) -> npt.NDArray[Any]:
    count = int(count)
    itemsize = int(np.empty([], dtype = dtype).itemsize)
    end_offs = offset + itemsize * count
    return (
        data[offset:end_offs]
        .view(dtype = dtype)[:count]
    )

def data_read_version_size(data, offset: int, version: int):
    if version == 1:
        return data_get(data, offset, np.uint32)[0], 4
    elif version == 2 or version == 3:
        return data_get(data, offset, np.uint64)[0], 8
    else:
        raise ValueError(f'Sorry, file appears to be version {version} which we cannot handle')


def data_read_string(data, offset: int, version: int):
    str_length, str_length_len = data_read_version_size(data, offset, version)
    # 在内存上切出来string部分的数据
    byte = data[offset+int(str_length_len):offset+int(str_length_len)+int(str_length)]
    value = byte.tobytes().decode('utf-8') # 编码成 utf-8
    len = int(str_length_len + str_length)
    return value, len


def readMetadataValue(data, type, offset, version):
    if type == GGUFValueType.UINT8:
        return data_get(data, offset, np.uint8)[0], 1
    elif type == GGUFValueType.INT8:
        return data_get(data, offset, np.int8)[0], 1
    elif type == GGUFValueType.UINT16:
        return data_get(data, offset, np.uint16)[0], 2
    elif type == GGUFValueType.INT16:
        return data_get(data, offset, np.int16)[0], 2
    elif type == GGUFValueType.UINT32:
        return data_get(data, offset, np.uint32)[0], 4
    elif type == GGUFValueType.INT32:
        return data_get(data, offset, np.int32)[0], 4
    elif type == GGUFValueType.FLOAT32:
        return data_get(data, offset, np.float32)[0], 4
    elif type == GGUFValueType.BOOL:
        return data_get(data, offset, np.uint8)[0], 1
    elif type == GGUFValueType.STRING:
        return data_read_string(data, offset, version=version)
    elif type == GGUFValueType.ARRAY:
        typeArray = data_get(data, offset, np.uint32)
        typeLength = 4
        lengthArray, lengthLength = data_read_version_size(data, offset + typeLength, version=version)
        length = typeLength + lengthLength

        arrayValues = []
        for i in range(lengthArray):
            value, len = readMetadataValue(data, typeArray, offset= offset + length, version=version)
            arrayValues.append(value)
            length += len

        return arrayValues, length
    elif type == GGUFValueType.UINT64:
        return data_get(data, offset, np.uint64)[0], 8
    elif type == GGUFValueType.INT64:
        return data_get(data, offset, np.int64)[0], 8
    elif type == GGUFValueType.FLOAT64:
        return data_get(data, offset, np.float64)[0], 8
    else:
        raise ValueError(f'Sorry, un-supported GGUFValueType {type}!')



def add_meta_info(write_path, origin_file: str):
    writer: GGUFWriter = None
    data = np.memmap(origin_file, mode = 'r')

    offs = 0
    magic = data_get(data, offs, np.uint32).tobytes()
    print("magic: ", magic.decode('utf-8'))
    # if (magic != b'GGUF'):
    #     print("is not gguf file")
    #     sys.exit(1)

    offs += 4
    version = data_get(data, offs, np.uint32)
    if not check_version(version):
        raise ValueError(f'Sorry, file appears to be version {version} which we cannot handle')

    print("version:", version)
    offs += 4
    tensor_count, tensor_count_len = data_read_version_size(data, offs, version)
    offs += tensor_count_len
    kv_count, kv_count_len = data_read_version_size(data, offs, version)
    offs += kv_count_len

    print("tensor_count: ", tensor_count)
    print("kv_count: ", kv_count)

    metadata = {} # use dictionary to store parsed data.
    modelarch = None
    # 解析 gguf 头部信息
    for i in range(kv_count):
        # 获取key
        key, k_len = data_read_string(data, offs, version)
        offs += k_len
        
        # 获取value的数值类型
        type = data_get(data, offs, np.uint32)[0]
        offs += 4

        # 获取value
        value, len = readMetadataValue(data, type, offs, version)

        if key == Keys.General.ARCHITECTURE:
            modelarch = value
            writer = GGUFWriter(write_path, modelarch)
        elif key == Keys.General.QUANTIZATION_VERSION:
            writer.add_quantization_version(value)
        elif key == Keys.General.ALIGNMENT:
            writer.add_custom_alignment(value)
        elif key == Keys.General.NAME:
            writer.add_name(value)
        elif key == Keys.General.AUTHOR:
            writer.add_author(value)
        elif key == Keys.General.URL:
            writer.add_url(value)
        elif key == Keys.General.DESCRIPTION:
            writer.add_description(value)
        elif key == Keys.General.LICENSE:
            writer.add_string(key, value)
        elif key == Keys.General.SOURCE_URL:
            writer.add_source_url(value)
        elif key == Keys.General.SOURCE_HF_REPO:
            writer.add_source_hf_repo(value)
        elif key == Keys.General.FILE_TYPE:
            writer.add_file_type(value)
        elif key == Keys.LLM.CONTEXT_LENGTH.format(arch=modelarch):
            writer.add_context_length(value)
        elif key == Keys.LLM.EMBEDDING_LENGTH.format(arch=modelarch):
            writer.add_embedding_length(value)
        elif key == Keys.LLM.BLOCK_COUNT.format(arch=modelarch):
            writer.add_block_count(value)
        elif key == Keys.LLM.FEED_FORWARD_LENGTH.format(arch=modelarch):
            writer.add_feed_forward_length(value)
        elif key == Keys.LLM.USE_PARALLEL_RESIDUAL.format(arch=modelarch):
            writer.add_parallel_residual(value)
        elif key == Keys.LLM.TENSOR_DATA_LAYOUT.format(arch=modelarch):
            writer.add_tensor_data_layout(value)
        elif key == Keys.Attention.HEAD_COUNT.format(arch=modelarch):
            writer.add_head_count(value)
        elif key == Keys.Attention.HEAD_COUNT_KV.format(arch=modelarch):
            writer.add_head_count_kv(value)
        elif key == Keys.Attention.MAX_ALIBI_BIAS.format(arch=modelarch):
            writer.add_max_alibi_bias(value)
        elif key == Keys.Attention.CLAMP_KQV.format(arch=modelarch):
            writer.add_clamp_kqv(value)
        elif key == Keys.Attention.LAYERNORM_EPS.format(arch=modelarch):
            writer.add_layer_norm_eps(value)
        elif key == Keys.Attention.LAYERNORM_RMS_EPS.format(arch=modelarch):
            writer.add_layer_norm_rms_eps(value)
        elif key == Keys.Rope.DIMENSION_COUNT.format(arch=modelarch):
            writer.add_rope_dimension_count(value)
        elif key == Keys.Rope.FREQ_BASE.format(arch=modelarch):
            writer.add_rope_freq_base(value)
        elif key == Keys.Rope.SCALING_TYPE.format(arch=modelarch):
            writer.add_rope_scaling_type(value)
        elif key == Keys.Rope.SCALING_FACTOR.format(arch=modelarch):
            writer.add_rope_scaling_factor(value)
        elif key == Keys.Rope.SCALING_ORIG_CTX_LEN.format(arch=modelarch):
            writer.add_rope_scaling_orig_ctx_len(value)
        elif key == Keys.Rope.SCALING_FINETUNED.format(arch=modelarch):
            writer.add_rope_scaling_finetuned(value)
        elif key == Keys.Tokenizer.MODEL:
            writer.add_tokenizer_model(value)
        elif key == Keys.Tokenizer.LIST:
            writer.add_token_list(value)
        elif key == Keys.Tokenizer.TOKEN_TYPE:
            writer.add_token_types(value)
        elif key == Keys.Tokenizer.SCORES:
            writer.add_token_scores(value)
        elif key == Keys.Tokenizer.MERGES:
            writer.add_token_merges(value)
        elif key == Keys.Tokenizer.BOS_ID:
            writer.add_bos_token_id(value)
        elif key == Keys.Tokenizer.EOS_ID:
            writer.add_eos_token_id(value)
        elif key == Keys.Tokenizer.UNK_ID:
            writer.add_unk_token_id(value)
        elif key == Keys.Tokenizer.SEP_ID:
            writer.add_sep_token_id(value)
        elif key == Keys.Tokenizer.PAD_ID:
            writer.add_pad_token_id(value)
        elif key == Keys.Tokenizer.ADD_BOS:
            writer.add_add_bos_token(value)
        elif key == Keys.Tokenizer.ADD_EOS:
            writer.add_add_eos_token(value)
        elif key == Keys.Tokenizer.HF_JSON:
            writer.add_string(key, value)
        elif key == Keys.Tokenizer.RWKV:
            writer.add_string(key, value)
        elif key == Keys.PowerInfer.SPARSE_THRESHOLD:
            writer.add_sparse_threshold(value)
        elif key == Keys.Split.VRAM_CAPACITY:
            writer.add_uint32(key, value)
        else:
            raise ValueError(f"Unknown key: {key}")
        if len > 100:
            print("i = ", i, ", k-v = ", key, ":", value[:100])
        else:
            print("i = ", i, ", k-v = ", key, ":", value)
        offs += len
        metadata[key] = value
    return writer

def main():
    parser = argparse.ArgumentParser(
        description="Permute FFN matrices in a GGUF file and generate a corresponding metadata file."
    )
    parser.add_argument("--source_file", required=True, help="Path to the source GGUF model file.")
    parser.add_argument("--dest_file", required=True, help="Path to the destination GGUF model file (will be modified in-place).")
    parser.add_argument("--activation_path", required=True, help="Path to the directory containing activation_{i}.pt files.")
    parser.add_argument("--layer_count", type=int, required=True, help="Total number of layers in the model.")
    parser.add_argument("--output_file", required=True, help="Path for the output metadata file with custom header.")
    
    args = parser.parse_args()

    sorted_freqs, sort_pos_map, origin_pos_map, permutations = prepare_metadata_and_permutations(
        args.activation_path, args.layer_count
    )
    print(f"⚙️ Step 2: Applying permutations from '{args.source_file}' to '{args.dest_file}'...")
    reader_a = GGUFReader(args.source_file, mode='r')
    tensors_a = {t.name: t for t in reader_a.tensors}
    
    has_prcessed_tensors = set()
    # 0. 先添加元信息
    gguf_dst = add_meta_info(args.dest_file, args.source_file)
    # 1. 处理ffn
    add_ffn_modified_tensors(tensors_a, gguf_dst, permutations, has_prcessed_tensors)
    # 2. 将预测器的fc2进行重排
    add_fc2(tensors_a, gguf_dst, permutations, has_prcessed_tensors)
    
    # 3. 处理非quantized和非ffn的参数
    add_not_modified_tensors(tensors_a, gguf_dst, has_prcessed_tensors)
    gguf_dst.write_header_to_file()
    gguf_dst.write_kv_data_to_file()
    gguf_dst.write_tensors_to_file()
    gguf_dst.close()
    # 在文件写入完成后，用自定义魔数覆盖文件头
    try:
        with open(args.dest_file, "r+b") as fout:
            POWERINFER_MAGIC = int.from_bytes(b"PWRI", "little")
            fout.seek(0)
            fout.write(struct.pack("<I", POWERINFER_MAGIC))
            fout.write(struct.pack("<I", 3))
        print(f" -> Custom header 'PWRI' written to '{args.dest_file}'.")
    except Exception as e:
        print(f"    [ERROR] Failed to write custom header: {e}", file=sys.stderr)

    freqs = get_freqs(
        args.activation_path, args.layer_count
    )
    write_meta_file(args.output_file, freqs)
    print("✅ All tasks completed successfully!")
        

if __name__ == "__main__":
    main()
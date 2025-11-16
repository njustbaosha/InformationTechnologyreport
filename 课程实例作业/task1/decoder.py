import pandas as pd

# ---------------------- 1. 数据预处理 ----------------------
def load_raw_data(file_path):
    try:
        df = pd.read_excel(file_path, engine='openpyxl')
    except ImportError:
        raise ImportError("请安装openpyxl：pip install openpyxl")
    except FileNotFoundError:
        raise FileNotFoundError(f"Excel未找到：{file_path}")
    
    col_name = 'GB_GBN_solar_generation_actual'
    if col_name not in df.columns:
        raise ValueError(f"Excel无列：{col_name}")
    
    data = df[col_name].dropna().tolist()
    return [int(x) for x in data]

def bit16_to_num(bit_str):
    """16位二进制→整数（还原终止符-1）"""
    num = int(bit_str, 2)
    return -1 if num == 65535 else num  # 16位全1对应终止符-1

# ---------------------- 2. 修复的LZ77解码（与编码对称） ----------------------
class LZ77:
    def __init__(self, window_size=50, buffer_size=10):
        self.window_size = window_size
        self.buffer_size = buffer_size
        self.terminator = -1  # 与编码一致的终止符

    def decode(self, encoded_triplets):
        data = []
        print(f"🔄 LZ77解码中（{len(encoded_triplets)}个三元组）...")
        
        for idx, (offset, length, next_val) in enumerate(encoded_triplets):
            # 1. 复制重复序列（严格按编码时的window逻辑，若offset越界则报错提示编码问题）
            if length > 0:
                start_idx = len(data) - offset
                if start_idx < 0:
                    print(f"⚠️  三元组{idx}：offset={offset}超过已解码数据长度{len(data)}，跳过复制")
                else:
                    # 确保复制长度不超过已解码数据
                    copy_len = min(length, len(data) - start_idx)
                    if copy_len < length:
                        print(f"⚠️  三元组{idx}：仅复制{copy_len}个字符（原长度{length}）")
                    data.extend(data[start_idx:start_idx + copy_len])
            
            # 2. 添加next_val（遇到终止符则停止，避免添加无效数据）
            if next_val == self.terminator:
                print(f"✅ 遇到终止符，解码停止")
                break
            data.append(next_val)
        
        print(f"✅ LZ77解码完成：解码数据量={len(data)}")
        return data

# ---------------------- 3. 汉明码解码（不变，确保字符串处理） ----------------------
class HammingCode74:
    @staticmethod
    def decode_7bit(bit7_str):
        # 强制字符串+补全7位
        bit7_str = str(bit7_str).strip().zfill(7)[:7]
        if len(bit7_str) != 7:
            raise ValueError(f"汉明码需7位，当前：{bit7_str}（长度{len(bit7_str)}）")
        
        p3, p2, d3, p1, d2, d1, d0 = [int(c) for c in bit7_str]
        # 计算校验和
        s3 = (p3 + d3 + d2 + d1) % 2
        s2 = (p2 + d3 + d2 + d0) % 2
        s1 = (p1 + d3 + d1 + d0) % 2
        error_pos = s3 * 4 + s2 * 2 + s1 * 1
        
        # 纠正错误
        if error_pos != 0:
            idx = 7 - error_pos
            bit7_list = list(bit7_str)
            bit7_list[idx] = '1' if bit7_list[idx] == '0' else '0'
            p3, p2, d3, p1, d2, d1, d0 = [int(c) for c in bit7_list]
        
        return f"{d3}{d2}{d1}{d0}"

# ---------------------- 4. 解码流程（确保三元组解析正确） ----------------------
def full_decode(encoded_csv_path, lz77, hamming, lz77_triplet_count):
    # 读取CSV（强制字符串）
    try:
        df = pd.read_csv(encoded_csv_path, dtype={'hamming_code': str})
        hamming_codes = df['hamming_code'].str.strip().dropna().tolist()
    except FileNotFoundError:
        raise FileNotFoundError(f"编码CSV未找到：{encoded_csv_path}")
    except KeyError:
        raise KeyError("CSV无列：hamming_code")
    
    # 校验汉明码数量
    expected_count = 12 * lz77_triplet_count
    if len(hamming_codes) != expected_count:
        raise ValueError(f"汉明码数量不匹配：实际{len(hamming_codes)}，预期{expected_count}（12×{lz77_triplet_count}）")
    print(f"✅ 读取汉明码：{len(hamming_codes)}个（符合预期）")
    
    # 解析三元组
    lz77_triplets = []
    print(f"🔄 汉明码解码中（{lz77_triplet_count}个三元组）...")
    
    for i in range(0, len(hamming_codes), 12):
        # 解析offset（4个汉明码）
        offset_parts = []
        for j in range(4):
            code = hamming_codes[i + j]
            offset_parts.append(hamming.decode_7bit(code))
        offset = bit16_to_num(''.join(offset_parts))
        
        # 解析length（4个汉明码）
        length_parts = []
        for j in range(4):
            code = hamming_codes[i + 4 + j]
            length_parts.append(hamming.decode_7bit(code))
        length = bit16_to_num(''.join(length_parts))
        
        # 解析next_val（4个汉明码）
        next_val_parts = []
        for j in range(4):
            code = hamming_codes[i + 8 + j]
            next_val_parts.append(hamming.decode_7bit(code))
        next_val = bit16_to_num(''.join(next_val_parts))
        
        lz77_triplets.append((offset, length, next_val))
        if len(lz77_triplets) == lz77_triplet_count:
            break
    
    # LZ77解码
    decoded_data = lz77.decode(lz77_triplets)
    return decoded_data

# ---------------------- 5. 一致性验证 ----------------------
def verify_consistency(raw_data, decoded_data):
    print("\n" + "="*50)
    print("📊 数据一致性验证报告")
    print("="*50)
    print(f"原始数据量：{len(raw_data)}")
    print(f"解码数据量：{len(decoded_data)}")
    
    # 若数据量不一致，直接提示
    if len(decoded_data) != len(raw_data):
        print(f"❌ 数据量不一致：解码比原始少{len(raw_data)-len(decoded_data)}个")
        # 对比已解码的部分
        min_len = min(len(raw_data), len(decoded_data))
        diff_count = 0
        print(f"\n❌ 前10处不一致位置：")
        for idx in range(min_len):
            if raw_data[idx] != decoded_data[idx]:
                print(f"位置{idx}：原始={raw_data[idx]}, 解码={decoded_data[idx]}")
                diff_count += 1
                if diff_count >= 10:
                    break
        return False
    else:
        # 数据量一致，全量对比
        is_consistent = raw_data == decoded_data
        print(f"一致性结果：{'✅ 完全一致' if is_consistent else '❌ 存在不一致'}")
        if not is_consistent:
            print(f"\n❌ 前10处不一致位置：")
            diff_count = 0
            for idx in range(len(raw_data)):
                if raw_data[idx] != decoded_data[idx]:
                    print(f"位置{idx}：原始={raw_data[idx]}, 解码={decoded_data[idx]}")
                    diff_count += 1
                    if diff_count >= 10:
                        break
        return is_consistent

# ---------------------- 主函数（配置路径和参数） ----------------------
if __name__ == "__main__":
    # ---------------------- 关键配置（必须与encode.py一致！） ----------------------
    EXCEL_PATH = "F:/课内资料/智能电网信息技术/课程实例作业/task1/数据处理1.xlsx"
    ENCODED_CSV_PATH = "F:/课内资料/智能电网信息技术/课程实例作业/task1/encoded_data_fixed.csv"
    LZ77_TRIPLET_COUNT = 61833  # 从encode.py日志获取（必须准确！）
    LZ77_WINDOW_SIZE = 50       # 与encode.py一致
    LZ77_BUFFER_SIZE = 10      # 与encode.py一致
    # --------------------------------------------------------------------------
    
    lz77 = LZ77(window_size=LZ77_WINDOW_SIZE, buffer_size=LZ77_BUFFER_SIZE)
    hamming = HammingCode74()
    
    try:
        raw_data = load_raw_data(EXCEL_PATH)
        decoded_data = full_decode(ENCODED_CSV_PATH, lz77, hamming, LZ77_TRIPLET_COUNT)
        verify_consistency(raw_data, decoded_data)
    except Exception as e:
        print(f"❌ 解码失败：{str(e)}")
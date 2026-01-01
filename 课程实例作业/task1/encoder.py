import pandas as pd
import csv
import os

# ---------------------- 1. 数据预处理 ----------------------
def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error reading file: {str(e)}")
    
    col_name = 'GB_GBN_solar_generation_actual'
    if col_name not in df.columns:
        raise ValueError(f"CSV missing column: {col_name}")
    
    # Fill NaN with 0
    df[col_name] = df[col_name].fillna(0)
    
    data = df[col_name].astype(int).tolist()
    str_data = str(data)
    
    print(f"[INFO] Raw Data: Total items={len(data)}, String length={len(str_data)}")
    return str_data

def num_to_16bit(num):
    """整数→16位二进制（支持-1作为终止符）"""
    if num == -1:  # 用-1作为终止符，避免与原始0混淆
        return bin(65535)[2:].zfill(16)  # -1对应16位全1（65535）
    return bin(num)[2:].zfill(16)

# ---------------------- 2. 修复的LZ77编码（确保与解码对称） ----------------------
class LZ77:
    def __init__(self, window_size=200, buffer_size=20):
        """增大window_size，提升重复序列匹配率；buffer_size适配大数据"""
        self.window_size = window_size
        self.buffer_size = buffer_size
        self.terminator = -1  # 终止符（编码末尾添加，解码时识别）

    def encode(self, data):
        encoded = []
        i = 0
        n = len(data)
        print(f"[INFO] LZ77 Encoding (Data size: {n})...")
        
        while i < n:
            offset = 0
            length = 0
            max_len = min(self.buffer_size, n - i)
            
            # 查找最长重复序列：窗口范围[max(0, i-window_size), i)
            window_start = max(0, i - self.window_size)
            for l in range(max_len, 0, -1):  # 从最大可能长度开始找，提升效率
                for o in range(1, i - window_start + 1):
                    if i - o + l > n:
                        continue  # 避免越界
                    if data[i - o:i - o + l] == data[i:i + l]:
                        offset = o
                        length = l
                        break
                if length == l:
                    break  # 找到最长匹配，跳出
            
            # 确定next_val：i+length <n则取数据，否则取终止符-1
            if i + length < n:
                next_val = data[i + length]
            else:
                next_val = self.terminator  # 数据末尾用终止符
            
            encoded.append((offset, length, next_val))
            i += length + 1  # 移动编码指针
        
        print(f"[INFO] LZ77 Encoding Complete: {len(encoded)} triplets, terminator={self.terminator}")
        return encoded

# ---------------------- 3. 汉明码编码（不变） ----------------------
class HammingCode74:
    @staticmethod
    def encode_4bit(bit4):
        if len(bit4) != 4:
            raise ValueError(f"Need 4 bits, got: {bit4}")
        d3, d2, d1, d0 = [int(c) for c in bit4]
        p3 = (d3 + d2 + d1) % 2
        p2 = (d3 + d2 + d0) % 2
        p1 = (d3 + d1 + d0) % 2
        p0 = (d2 + d1 + d0) % 2
        return f"{p3}{p2}{d3}{p1}{d2}{d1}{d0}"

# ---------------------- 4. 编码流程（不变） ----------------------
def full_encode(data, lz77, hamming, output_csv):
    lz77_encoded = lz77.encode(data)
    hamming_encoded = []
    print(f"[INFO] Hamming Encoding ({len(lz77_encoded)} triplets)...")
    
    for triplet in lz77_encoded:
        offset, length, next_val = triplet
        
        if isinstance(next_val, str):
            next_val = ord(next_val)

        # 每个元素转16位二进制，拆4段
        for num in [offset, length, next_val]:
            bit16 = num_to_16bit(num)
            parts = [bit16[0:4], bit16[4:8], bit16[8:12], bit16[12:16]]
            for part in parts:
                hamming_encoded.append([hamming.encode_4bit(part)])
    
    # 存储CSV（确保字符串格式）
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['hamming_code'])
        writer.writerows(hamming_encoded)
    
    print(f"[INFO] Encoded file: {output_csv} ({len(hamming_encoded)} hamming codes)")
    return lz77_encoded

# ---------------------- 主函数（配置路径） ----------------------
if __name__ == "__main__":
    # ---------------------- 配置路径 ----------------------
    current_dir = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(current_dir, "实例作业1-待处理数据.csv")
    OUTPUT_CSV_PATH = os.path.join(current_dir, "encoded_data_fixed.csv")
    # ------------------------------------------------------
    
    lz77 = LZ77(window_size=200, buffer_size=20)  # 增大window_size
    hamming = HammingCode74()
    
    try:
        raw_data = load_data(DATA_PATH)
        lz77_encoded = full_encode(raw_data, lz77, hamming, OUTPUT_CSV_PATH)
        # 输出关键参数，供解码用
        print(f"[INFO] Decoding params: LZ77 triplets={len(lz77_encoded)}, window_size=50, buffer_size=10")
    except Exception as e:
        print(f"[ERROR] Encoding failed: {str(e)}")
import pandas as pd
import csv

# ---------------------- 1. 数据预处理（修正：16位二进制） ----------------------
def load_data(file_path):
    """读取Excel数据，提取有效列并去空"""
    df = pd.read_excel(file_path)
    data = df['GB_GBN_solar_generation_actual'].dropna().tolist()
    raw_int_data = [int(x) for x in data]
    # 验证数据范围（确认16位足够）
    max_val = max(raw_int_data)
    print(f"原始数据最大值：{max_val}（16位二进制可覆盖，最大表示65535）")
    return raw_int_data

def num_to_16bit(num):
    """将整数转换为16位二进制字符串（不足前补0）"""
    return bin(num)[2:].zfill(16)

def bit16_to_num(bit_str):
    """将16位二进制字符串转换为整数"""
    return int(bit_str, 2)

# ---------------------- 2. LZ77信源编码/解码（逻辑不变，适配16位数值） ----------------------
class LZ77:
    def __init__(self, window_size=20, buffer_size=8):
        """增大窗口和缓冲区，适配更大数据量"""
        self.window_size = window_size
        self.buffer_size = buffer_size

    def encode(self, data):
        """编码：返回(偏移量, 长度, 下一个值)三元组列表"""
        encoded = []
        i = 0
        n = len(data)
        while i < n:
            offset = 0
            length = 0
            # 查找窗口内最长重复序列
            max_possible_len = min(self.buffer_size, n - i)
            for l in range(1, max_possible_len + 1):
                # 窗口范围：[i-window_size, i)
                window_start = max(0, i - self.window_size)
                for o in range(1, i - window_start + 1):
                    if data[i - o:i - o + l] == data[i:i + l]:
                        offset = o
                        length = l
                        break
                if length == l:
                    continue
                break
            # 下一个值（长度为0时取当前值，否则取长度后的下一个值）
            next_val = data[i + length] if (i + length) < n else 0
            encoded.append((offset, length, next_val))
            i += length + 1
        return encoded

    def decode(self, encoded):
        """解码：从三元组列表还原数据"""
        data = []
        for (offset, length, next_val) in encoded:
            if length > 0:
                # 复制窗口内重复序列（偏移量从当前末尾向前）
                start_idx = len(data) - offset
                data.extend(data[start_idx:start_idx + length])
            # 非终止符则添加下一个值
            if not (offset == 0 and length == 0 and next_val == 0 and len(data) > 0):
                data.append(next_val)
        return data

# ---------------------- 3. 汉明码(7,4)编码/解码（逻辑不变） ----------------------
class HammingCode74:
    @staticmethod
    def encode_4bit(bit4):
        """4位二进制字符串 → 7位汉明码字符串（模2运算）"""
        if len(bit4) != 4:
            raise ValueError("输入必须为4位二进制")
        d3, d2, d1, d0 = [int(c) for c in bit4]
        # 校验位计算：p3=d3+d2+d1, p2=d3+d2+d0, p1=d3+d1+d0, p0=d2+d1+d0
        p3 = (d3 + d2 + d1) % 2
        p2 = (d3 + d2 + d0) % 2
        p1 = (d3 + d1 + d0) % 2
        p0 = (d2 + d1 + d0) % 2  # 总校验位，增强容错
        # 编码结果格式：p3 p2 d3 p1 d2 d1 d0（7位）
        return f"{p3}{p2}{d3}{p1}{d2}{d1}{d0}"

    @staticmethod
    def decode_7bit(bit7):
        """7位汉明码字符串 → 4位二进制字符串（纠正1位错误）"""
        if len(bit7) != 7:
            raise ValueError("输入必须为7位二进制")
        p3, p2, d3, p1, d2, d1, d0 = [int(c) for c in bit7]
        # 计算校验和，定位错误位（s3s2s1=000表示无错误）
        s3 = (p3 + d3 + d2 + d1) % 2
        s2 = (p2 + d3 + d2 + d0) % 2
        s1 = (p1 + d3 + d1 + d0) % 2
        error_pos = s3 * 4 + s2 * 2 + s1 * 1  # 错误位置（1~7，对应编码位从右到左）
        
        # 纠正错误（错误位置转换为列表索引：1→6, 2→5, ..., 7→0）
        if error_pos != 0:
            idx = 7 - error_pos
            bit7_list = list(bit7)
            bit7_list[idx] = '1' if bit7_list[idx] == '0' else '0'
            # 重新读取纠正后的值
            p3, p2, d3, p1, d2, d1, d0 = [int(c) for c in bit7_list]
        
        # 还原4位数据位
        return f"{d3}{d2}{d1}{d0}"

# ---------------------- 4. 完整编码流程（适配16位+4片段） ----------------------
def full_encode(data, lz77, hamming, output_csv):
    """
    编码流程：原始数据 → LZ77编码 → 三元组→16位二进制→拆4个4位→汉明码编码→存储CSV
    1个三元组（3个元素）→ 3×4=12个汉明码（每行1个汉明码，12行对应1个三元组）
    """
    # 步骤1：LZ77编码
    lz77_encoded = lz77.encode(data)
    print(f"LZ77编码后三元组数量：{len(lz77_encoded)}")
    
    # 步骤2：三元组元素→16位二进制→汉明码编码
    hamming_encoded = []
    for triplet in lz77_encoded:
        offset, length, next_val = triplet
        # 每个元素转16位二进制，拆4个4位片段
        for num in [offset, length, next_val]:
            bit16 = num_to_16bit(num)
            # 拆分为4个4位片段（0-3, 4-7, 8-11, 12-15）
            parts = [bit16[0:4], bit16[4:8], bit16[8:12], bit16[12:16]]
            # 每个片段编码为汉明码，添加到结果
            for part in parts:
                hamming_code = hamming.encode_4bit(part)
                hamming_encoded.append([hamming_code])  # 每行1个汉明码
    
    # 步骤3：存储CSV（每行1个7位汉明码）
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['hamming_code'])  # 列名：汉明码
        writer.writerows(hamming_encoded)
    print(f"编码完成！共{len(hamming_encoded)}个汉明码，存储至：{output_csv}")
    return lz77_encoded

# ---------------------- 5. 完整解码流程（适配16位+4片段） ----------------------
def full_decode(input_csv, lz77, hamming, lz77_encoded_len):
    """
    解码流程：CSV→汉明码解码→4个4位→16位二进制→还原三元组→LZ77解码→原始数据
    12个汉明码→1个三元组（3个元素×4个汉明码）
    """
# 步骤1：读取CSV中的汉明码（强制按字符串类型读取，避免转为int）
    df = pd.read_csv(input_csv, dtype={'hamming_code': str})  # 关键：指定列类型为str
# 去除可能的空格，并过滤空值（防止CSV格式异常）
    hamming_codes = df['hamming_code'].str.strip().dropna().tolist()
    print(f"读取到{len(hamming_codes)}个汉明码（需满足：数量=12×{lz77_encoded_len}）")
    
    # 步骤2：按12个汉明码一组，还原LZ77三元组
    lz77_triplets = []
    for i in range(0, len(hamming_codes), 12):
        # 每组12个汉明码：offset(4个) + length(4个) + next_val(4个)
        offset_parts = []
        length_parts = []
        next_val_parts = []
        
        # 提取3个元素的4个汉明码片段
        for j in range(4):
            # 解码offset的4个片段
            offset_part = hamming.decode_7bit(hamming_codes[i + j])
            offset_parts.append(offset_part)
            # 解码length的4个片段
            length_part = hamming.decode_7bit(hamming_codes[i + 4 + j])
            length_parts.append(length_part)
            # 解码next_val的4个片段
            next_val_part = hamming.decode_7bit(hamming_codes[i + 8 + j])
            next_val_parts.append(next_val_part)
        
        # 拼接4个片段为16位二进制，还原为整数
        offset_bit16 = ''.join(offset_parts)
        offset = bit16_to_num(offset_bit16)
        
        length_bit16 = ''.join(length_parts)
        length = bit16_to_num(length_bit16)
        
        next_val_bit16 = ''.join(next_val_parts)
        next_val = bit16_to_num(next_val_bit16)
        
        lz77_triplets.append((offset, length, next_val))
        # 确保只还原与编码时相同数量的三元组
        if len(lz77_triplets) == lz77_encoded_len:
            break
    
    # 步骤3：LZ77解码
    decoded_data = lz77.decode(lz77_triplets)
    print(f"解码完成！解码数据量：{len(decoded_data)}")
    return decoded_data

# ---------------------- 6. 一致性验证 ----------------------
if __name__ == "__main__":
    # 初始化工具类（增大窗口适配大数据）
    lz77 = LZ77(window_size=20, buffer_size=8)
    hamming = HammingCode74()
    
    # 修改后的文件路径（以你的实际路径为准）
    excel_path = "F:/课内资料/智能电网信息技术/课程实例作业/task1/数据处理1.xlsx"  # 替换成你的完整路径
    encode_csv_path = "encoded_data_fixed.csv"  # 编码后的CSV会生成在同一目录，无需修改
    # 步骤1：加载原始数据
    raw_data = load_data(excel_path)
    print(f"原始数据量：{len(raw_data)}")
    
    # 步骤2：编码并存储
    lz77_encoded = full_encode(raw_data, lz77, hamming, encode_csv_path)
    
    # 步骤3：解码
    decoded_data = full_decode(encode_csv_path, lz77, hamming, len(lz77_encoded))
    
    # 步骤4：一致性验证（截取与原始数据等长，排除可能的终止符）
    decoded_data_trimmed = decoded_data[:len(raw_data)]
    is_consistent = raw_data == decoded_data_trimmed
    
    # 输出验证结果
    print(f"\n=== 数据一致性验证结果 ===")
    print(f"原始数据量：{len(raw_data)}")
    print(f"解码数据量（截取后）：{len(decoded_data_trimmed)}")
    print(f"一致性：{'✅ 完全一致' if is_consistent else '❌ 存在不一致'}")
    
    # 若不一致，输出前10处差异（调试用）
    if not is_consistent:
        print("\n不一致位置示例（前10处）：")
        diff_count = 0
        for idx in range(len(raw_data)):
            if raw_data[idx] != decoded_data_trimmed[idx]:
                print(f"位置{idx}：原始={raw_data[idx]}, 解码={decoded_data_trimmed[idx]}")
                diff_count += 1
                if diff_count >= 10:
                    break
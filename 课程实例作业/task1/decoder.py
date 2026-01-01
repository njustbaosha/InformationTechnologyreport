import pandas as pd
import csv
import os
import ast

# ---------------------- 1. Hamming Decoding ----------------------
class HammingCode74:
    @staticmethod
    def decode_7bit(bit7_str):
        """
        Decodes a 7-bit Hamming code string to 4 bits of data.
        Corrects single bit errors.
        Input format: p3 p2 d3 p1 d2 d1 d0
        """
        # Ensure we have a string of length 7
        bit7_str = str(bit7_str).strip()
        if len(bit7_str) != 7:
            # Try to pad if it's short (though it shouldn't be if read correctly)
            bit7_str = bit7_str.zfill(7)
            if len(bit7_str) != 7:
                 raise ValueError(f"Invalid Hamming code length: {len(bit7_str)}")
        
        # Parse bits
        try:
            bits = [int(c) for c in bit7_str]
        except ValueError:
             raise ValueError(f"Invalid Hamming code content: {bit7_str}")

        p3, p2, d3, p1, d2, d1, d0 = bits
        
        # Calculate syndromes based on encoder logic:
        # p3 = (d3 + d2 + d1) % 2  => p3 + d3 + d2 + d1 = 0
        # p2 = (d3 + d2 + d0) % 2  => p2 + d3 + d2 + d0 = 0
        # p1 = (d3 + d1 + d0) % 2  => p1 + d3 + d1 + d0 = 0
        
        s3 = (p3 + d3 + d2 + d1) % 2
        s2 = (p2 + d3 + d2 + d0) % 2
        s1 = (p1 + d3 + d1 + d0) % 2
        
        # Syndrome vector (s3, s2, s1) maps to error position
        error_pos = -1
        if s3 == 1 and s2 == 1 and s1 == 1:
            error_pos = 2 # d3
        elif s3 == 1 and s2 == 1 and s1 == 0:
            error_pos = 4 # d2
        elif s3 == 1 and s2 == 0 and s1 == 1:
            error_pos = 5 # d1
        elif s3 == 0 and s2 == 1 and s1 == 1:
            error_pos = 6 # d0
        elif s3 == 1 and s2 == 0 and s1 == 0:
            error_pos = 0 # p3
        elif s3 == 0 and s2 == 1 and s1 == 0:
            error_pos = 1 # p2
        elif s3 == 0 and s2 == 0 and s1 == 1:
            error_pos = 3 # p1
            
        if error_pos != -1:
            # Flip the bit to correct error
            bits[error_pos] = 1 - bits[error_pos]
            # Update variables
            p3, p2, d3, p1, d2, d1, d0 = bits
            
        return f"{d3}{d2}{d1}{d0}"

# ---------------------- 2. LZ77 Decoding ----------------------
class LZ77:
    def __init__(self):
        self.terminator = -1

    def decode(self, triplets):
        """
        Decodes a list of (offset, length, next_val) triplets.
        """
        decoded_chars = []
        print(f"[INFO] LZ77 Decoding {len(triplets)} triplets...")
        
        for i, (offset, length, next_val) in enumerate(triplets):
            # 1. Copy from history
            if length > 0:
                start_index = len(decoded_chars) - offset
                if start_index < 0:
                    print(f"[WARNING] Triplet {i}: Offset {offset} exceeds history length {len(decoded_chars)}. Clamping.")
                    start_index = 0
                
                # Copy character by character to handle overlapping ranges (e.g. offset=1, length=5)
                for _ in range(length):
                    read_pos = len(decoded_chars) - offset
                    if read_pos < 0:
                         # Should not happen if start_index check passed, but safety first
                         decoded_chars.append(' ') # Placeholder or error handling
                    else:
                        decoded_chars.append(decoded_chars[read_pos])

            # 2. Append next_val
            if next_val == self.terminator:
                print("[INFO] Terminator reached.")
                break
            
            # next_val is an integer ASCII code
            decoded_chars.append(chr(next_val))
            
        return "".join(decoded_chars)

# ---------------------- 3. Helper Functions ----------------------
def bit16_to_num(bit16_str):
    """Converts 16-bit binary string to integer, handling -1 (65535)."""
    if not bit16_str:
        return 0
    val = int(bit16_str, 2)
    if val == 65535:
        return -1
    return val

def load_encoded_csv(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Read as string to preserve leading zeros in Hamming codes
    df = pd.read_csv(file_path, dtype={'hamming_code': str})
    if 'hamming_code' not in df.columns:
        raise ValueError("CSV missing 'hamming_code' column")
    
    # Drop NaNs and ensure strings
    codes = df['hamming_code'].dropna().astype(str).tolist()
    return codes

def save_decoded_data(data_str, output_path):
    # Try to convert back to list if it looks like a list representation
    # The encoder converted a list of ints to string: str([1, 2, 3])
    try:
        data_list = ast.literal_eval(data_str)
        if isinstance(data_list, list):
            # Save as CSV to match original input format
            df = pd.DataFrame(data_list, columns=['GB_GBN_solar_generation_actual'])
            df.to_csv(output_path, index=False)
            print(f"[INFO] Successfully parsed list and saved decoded data to {output_path}")
            return
    except Exception as e:
        print(f"[INFO] Could not parse as list ({e}), saving as raw text.")
    
    # Fallback: save as text
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(data_str)
    print(f"[INFO] Saved decoded raw string to {output_path}")

# ---------------------- Main ----------------------
def main():
    # Configure paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ENCODED_PATH = os.path.join(current_dir, "encoded_data_fixed.csv")
    DECODED_PATH = os.path.join(current_dir, "decoded_data.csv")
    
    print(f"[INFO] Input file: {ENCODED_PATH}")
    print(f"[INFO] Output file: {DECODED_PATH}")
    
    try:
        # 1. Load Hamming codes
        hamming_codes = load_encoded_csv(ENCODED_PATH)
        print(f"[INFO] Loaded {len(hamming_codes)} Hamming codes.")
        
        hamming = HammingCode74()
        lz77 = LZ77()
        
        triplets = []
        print("[INFO] Decoding Hamming codes to triplets...")
        
        # Process in chunks of 12
        # Structure: [Offset(4 codes), Length(4 codes), NextVal(4 codes)]
        
        i = 0
        total_codes = len(hamming_codes)
        
        while i + 12 <= total_codes:
            # --- Decode Offset (16 bits) ---
            offset_bits = ""
            for j in range(4):
                offset_bits += hamming.decode_7bit(hamming_codes[i+j])
            offset = bit16_to_num(offset_bits)
            
            # --- Decode Length (16 bits) ---
            length_bits = ""
            for j in range(4):
                length_bits += hamming.decode_7bit(hamming_codes[i+4+j])
            length = bit16_to_num(length_bits)
            
            # --- Decode Next Val (16 bits) ---
            val_bits = ""
            for j in range(4):
                val_bits += hamming.decode_7bit(hamming_codes[i+8+j])
            next_val = bit16_to_num(val_bits)
            
            triplets.append((offset, length, next_val))
            i += 12
            
            # Stop if terminator found
            if next_val == -1:
                break
                
        print(f"[INFO] Reconstructed {len(triplets)} triplets.")
        
        # 2. LZ77 Decode
        decoded_str = lz77.decode(triplets)
        
        # 3. Save Result
        save_decoded_data(decoded_str, DECODED_PATH)
        
    except Exception as e:
        print(f"[ERROR] Decoding failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

import os
import re
import glob
import json
from tqdm import tqdm
from bs4 import BeautifulSoup

def clean_text(text: str) -> str:
    """Membersihkan spasi berlebih, newline beruntun, dan karakter aneh."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def parse_single_xml(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "xml")

    # Root tag dokumen (biasanya <putusan> atau tag terluar)
    root = soup.find()
    
    # Ekstrak seluruh child tag tingkat pertama sebagai section
    sections = {}
    if root:
        for child in root.find_all(recursive=False):
            tag_name = child.name
            extracted_text = clean_text(child.get_text(separator=" "))
            
            # Jika tag muncul lebih dari sekali (misal beberapa <pertimbangan>), gabungkan
            if tag_name in sections:
                sections[tag_name] += "\n" + extracted_text
            else:
                sections[tag_name] = extracted_text

    # Gabungkan seluruh teks bersih tanpa tag XML
    full_clean_text = clean_text(soup.get_text(separator=" "))

    return {
        "file_name": os.path.basename(file_path),
        "metadata": root.attrs if root else {},
        "sections": sections,
        "total_words_clean": len(full_clean_text.split()),
        "full_text": full_clean_text
    }

def main():
    input_pattern = "data/raw/**/*.xml"
    output_file = "data/processed/parsed_decisions.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    xml_files = glob.glob(input_pattern, recursive=True)
    print(f"Menemukan {len(xml_files)} file XML. Memulai proses parsing...")

    success_count = 0
    with open(output_file, "w", encoding="utf-8") as out_f:
        for file_path in tqdm(xml_files, desc="Parsing XML"):
            try:
                parsed_data = parse_single_xml(file_path)
                out_f.write(json.dumps(parsed_data, ensure_ascii=False) + "\n")
                success_count += 1
            except Exception as e:
                print(f"\n[ERROR] Gagal mem-parse {file_path}: {e}")

    print(f"\nSelesai! {success_count}/{len(xml_files)} file berhasil disimpan ke {output_file}")

if __name__ == "__main__":
    main()
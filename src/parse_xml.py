import os
import re
import glob
import json
from tqdm import tqdm
from bs4 import BeautifulSoup

# Urutan section sesuai alur kronologis laporan putusan pengadilan
TARGET_SECTIONS = [
    "kepala_putusan",
    "identitas",
    "riwayat_penahanan",
    "riwayat_perkara",
    "riwayat_dakwaan",
    "fakta",
    "fakta_hukum",
    "riwayat_tuntutan",
    "pertimbangan_hukum",
    "amar_putusan",
    "penutup"
]

# Section paling krusial untuk meringkas substansi kasus & putusan (menghemat token)
CORE_SUMMARY_SECTIONS = [
    "identitas",
    "riwayat_dakwaan",
    "fakta_hukum",
    "riwayat_tuntutan",
    "pertimbangan_hukum",
    "amar_putusan"
]

def clean_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def parse_single_xml(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "xml")

    root = soup.find("putusan")
    metadata = root.attrs if root else {}

    sections = {}
    for sec_name in TARGET_SECTIONS:
        tags = soup.find_all(sec_name)
        if tags:
            combined = " ".join(clean_text(t.get_text(separator=" ")) for t in tags)
            sections[sec_name] = combined
        else:
            sections[sec_name] = ""

    # Gabungkan hanya section inti untuk input model summarization nanti
    core_text_parts = []
    for sec_name in CORE_SUMMARY_SECTIONS:
        if sections[sec_name]:
            header = sec_name.replace("_", " ").upper()
            core_text_parts.append(f"[{header}]\n{sections[sec_name]}")
    
    core_text = "\n\n".join(core_text_parts)

    return {
        "id": metadata.get("id", os.path.splitext(os.path.basename(file_path))[0]),
        "file_name": os.path.basename(file_path),
        "metadata": metadata,
        "sections": sections,
        "core_text": core_text,
        "core_words_count": len(core_text.split()),
        "total_words_count": sum(len(v.split()) for v in sections.values())
    }

def main():
    input_pattern = "dataset/**/*.xml"
    output_file = "data/processed/parsed_decisions.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    xml_files = glob.glob(input_pattern, recursive=True)
    print(f"Menemukan {len(xml_files)} file XML. Memulai proses parsing...")

    success_count = 0
    with open(output_file, "w", encoding="utf-8") as out_f:
        for file_path in tqdm(xml_files, desc="Parsing Putusan XML"):
            try:
                parsed_data = parse_single_xml(file_path)
                out_f.write(json.dumps(parsed_data, ensure_ascii=False) + "\n")
                success_count += 1
            except Exception as e:
                print(f"\n[ERROR] Gagal mem-parse {file_path}: {e}")

    print(f"\nSelesai! {success_count}/{len(xml_files)} dokumen berhasil disimpan ke {output_file}")

if __name__ == "__main__":
    main()
import glob
from bs4 import BeautifulSoup
from collections import Counter

# Ambil maksimal 100 file sampel untuk inspeksi cepat
xml_files = glob.glob("dataset/**/*.xml", recursive=True)[:100]

tag_counter = Counter()
attribute_samples = {}

for file_path in xml_files:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "xml")
        for tag in soup.find_all(True):
            tag_counter[tag.name] += 1
            if tag.attrs and tag.name not in attribute_samples:
                attribute_samples[tag.name] = tag.attrs

print(f"Total file sampel diperiksa: {len(xml_files)}\n")
print("=== DAFTAR TAG XML YANG DITEMUKAN ===")
for tag_name, count in tag_counter.most_common():
    attrs = attribute_samples.get(tag_name, {})
    print(f"- <{tag_name}> : muncul {count}x | Contoh atribut: {attrs}")
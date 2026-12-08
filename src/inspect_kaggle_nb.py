import json

with open(r"D:\SEMESTER5\Time Series\kaggle_pulled\pm2-5-boosting-penyetelan-jujur-surakarta.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        print(f"\n==================== CODE CELL {i} ====================")
        src_preview = "".join(cell.get("source", []))[:120].strip()
        print(f"Code preview: {src_preview} ...")
        outputs = cell.get("outputs", [])
        print(f"Jumlah output items: {len(outputs)}")
        for j, out in enumerate(outputs):
            otype = out.get("output_type")
            if otype == "stream":
                name = out.get("name")
                txt = "".join(out.get("text", []))
                print(f"  [Output {j} - Stream ({name})]:\n{txt.strip()}")
            elif otype in ("display_data", "execute_result"):
                data = out.get("data", {})
                for mime, val in data.items():
                    if mime == "text/plain":
                        preview = "".join(val)[:300].strip()
                        print(f"  [Output {j} - Plain text]:\n{preview}")
                    elif mime == "text/html":
                        print(f"  [Output {j} - HTML Table rendered! (len={len(''.join(val))})]")
                    elif mime.startswith("image/"):
                        print(f"  [Output {j} - Image ({mime}) rendered successfully!]")
            elif otype == "error":
                print(f"  [Output {j} - ERROR!]: {out.get('ename')}: {out.get('evalue')}")

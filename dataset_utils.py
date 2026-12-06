from pathlib import Path
import audformat
import pandas as pd

TRAIN_TABLE = 'emotion.categories.train.gold_standard'
TEST_TABLE = 'emotion.categories.test.gold_standard'

def locate_audio(root, relpath):
    root, rel = Path(root), Path(str(relpath))
    candidates = [rel if rel.is_absolute() else root / rel, root / 'wav' / rel.name, root / 'audio' / rel.name]
    for p in candidates:
        if p.is_file(): return p
    found = list(root.rglob(rel.name))
    return found[0] if found else None

def load_emodb_split(data_root, table_name):
    root = Path(data_root).resolve()
    db = audformat.Database.load(root)
    if table_name not in db:
        raise ValueError(f"Missing {table_name}. Ensure data/emodb directly contains EmoDB metadata and wav/.")
    frame = db[table_name].get()
    if 'emotion' not in frame.columns:
        raise ValueError(f"Expected 'emotion' column; got {list(frame.columns)}")
    rows, missing = [], []
    for rel, row in frame.iterrows():
        path = locate_audio(root, rel)
        if path is None: missing.append(str(rel))
        else: rows.append((path, str(row['emotion']).strip().lower()))
    if missing: print('Missing audio files:', len(missing), missing[:5])
    if not rows: raise RuntimeError('No audio files found. Check extraction path.')
    return rows

def load_custom_manifest(csv_path):
    csv_path = Path(csv_path).resolve()
    df = pd.read_csv(csv_path)
    if not {'filepath', 'emotion'}.issubset(df.columns):
        raise ValueError('CSV needs filepath,emotion columns.')
    rows = []
    for _, row in df.iterrows():
        p = Path(str(row.filepath))
        if not p.is_absolute(): p = (csv_path.parent / p).resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        rows.append((p, str(row.emotion).strip().lower()))
    return rows

"""Download the two SQaLe test parquet files via the Hugging Face dataset API."""
from pathlib import Path
import requests

root = Path(__file__).resolve().parent / 'data'
root.mkdir(parents=True, exist_ok=True)
for kind in ('Queries', 'Schemas'):
    response = requests.get('https://datasets-server.huggingface.co/parquet',
        params={'dataset': 'trl-lab/SQaLe-2-text-to-SQL-' + kind}, timeout=60)
    response.raise_for_status()
    shards = [p for p in response.json()['parquet_files'] if p['split'] == 'test']
    if len(shards) != 1:
        raise RuntimeError(f'Expected one test shard for {kind}, got {len(shards)}; inspect dataset version')
    dest = root / (kind.lower() + '_test.parquet')
    with requests.get(shards[0]['url'], stream=True, timeout=120) as download:
        download.raise_for_status()
        with dest.open('wb') as out:
            for chunk in download.iter_content(1024 * 1024):
                out.write(chunk)
    print(f'{dest}: {dest.stat().st_size} bytes')

"""Repair arXiv paper metadata without rebuilding FAISS embeddings.

Run from the project root: python src/fix_metadata.py
Dependencies: pip install requests
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests

CHUNKS_PATH = Path('data/chunks/chunks.jsonl')
METADATA_PATH = Path('data/vector_store/metadata.pkl')
FAISS_PATH = Path('data/vector_store/index.faiss')
REPORT_PATH = Path('data/vector_store/metadata_fix_report.json')
API_URL = 'https://export.arxiv.org/api/query'
ARXIV_RE = re.compile(r'(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)')
ATOM = '{http://www.w3.org/2005/Atom}'


def arxiv_id(item: dict) -> str | None:
    for field in ('arxiv_id', 'paper_id', 'source'):
        match = ARXIV_RE.search(str(item.get(field, '')))
        if match:
            return match.group(1)
    return None


def fetch_arxiv_metadata(ids: list[str], batch_size: int = 20) -> dict[str, dict]:
    session = requests.Session()
    session.headers.update({'User-Agent': 'AcademicResearchAssistant/1.0 (student research metadata updater)'})
    found = {}
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        print(f'Fetching arXiv metadata {start + 1}-{start + len(batch)} / {len(ids)}')
        for attempt in range(4):
            try:
                response = session.get(API_URL, params={'id_list': ','.join(batch)}, timeout=35)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f'Temporary HTTP {response.status_code}')
                response.raise_for_status()
                root = ET.fromstring(response.content)
                for entry in root.findall(f'{ATOM}entry'):
                    raw_id = entry.findtext(f'{ATOM}id', default='')
                    match = ARXIV_RE.search(raw_id)
                    if not match:
                        continue
                    key = match.group(1)
                    if key not in batch:
                        continue
                    title = ' '.join(entry.findtext(f'{ATOM}title', default='').split())
                    authors = [
                        ' '.join(a.findtext(f'{ATOM}name', default='').split())
                        for a in entry.findall(f'{ATOM}author')
                    ]
                    published = entry.findtext(f'{ATOM}published', default='')
                    if title and authors and published:
                        found[key] = {
                            'title': title,
                            'authors': authors,
                            'year': int(published[:4]),
                            'published': published[:10],
                            'arxiv_id': key,
                            'arxiv_url': f'https://arxiv.org/abs/{key}',
                        }
                break
            except (requests.RequestException, ET.ParseError) as exc:
                if attempt == 3:
                    print(f'WARNING: batch failed after retries: {exc}')
                else:
                    time.sleep(3 * (2 ** attempt))
        if start + batch_size < len(ids):
            time.sleep(3)
    return found


def main() -> None:
    if not CHUNKS_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError('Missing chunks.jsonl or metadata.pkl. Run from the project root.')
    if not FAISS_PATH.is_file():
        raise FileNotFoundError('Missing index.faiss; stopping to avoid an inconsistent vector store.')

    with CHUNKS_PATH.open('r', encoding='utf-8') as handle:
        chunks = [json.loads(line) for line in handle if line.strip()]
    # Only unpickle files created locally and trusted by you.
    with METADATA_PATH.open('rb') as handle:
        metadata = pickle.load(handle)
    if not isinstance(metadata, list) or len(chunks) != len(metadata):
        raise ValueError('Chunk and metadata counts differ; refusing to update.')
    chunk_ids = [c.get('chunk_id') for c in chunks]
    meta_ids = [m.get('chunk_id') for m in metadata]
    if chunk_ids != meta_ids or any(not x for x in chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError('Chunk IDs are missing, duplicated, or out of order; refusing to update.')

    ids = sorted({pid for item in chunks if (pid := arxiv_id(item))})
    print(f'Loaded {len(chunks)} chunks, {len(ids)} unique arXiv IDs')
    updates = fetch_arxiv_metadata(ids)
    print(f'Verified metadata for {len(updates)} / {len(ids)} papers')
    if not updates:
        print('No verified records retrieved. No files changed.')
        return

    changed_chunks = 0
    changed_papers = Counter()
    for chunk, meta in zip(chunks, metadata):
        key = arxiv_id(chunk)
        record = updates.get(key)
        if not record:
            continue
        for item in (chunk, meta):
            item.update(record)
        changed_chunks += 1
        changed_papers[key] += 1

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    for path in (CHUNKS_PATH, METADATA_PATH):
        backup = path.with_name(path.name + f'.bak_{timestamp}')
        shutil.copy2(path, backup)
        print(f'Backup: {backup}')

    chunks_temp = CHUNKS_PATH.with_name(CHUNKS_PATH.name + '.tmp')
    meta_temp = METADATA_PATH.with_name(METADATA_PATH.name + '.tmp')
    with chunks_temp.open('w', encoding='utf-8') as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    with meta_temp.open('wb') as handle:
        pickle.dump(metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
    chunks_temp.replace(CHUNKS_PATH)
    meta_temp.replace(METADATA_PATH)

    report = {
        'total_chunks': len(chunks),
        'arxiv_ids_found': len(ids),
        'papers_updated': len(changed_papers),
        'chunks_updated': changed_chunks,
        'unresolved_arxiv_ids': sorted(set(ids) - set(updates)),
        'updated_papers': dict(changed_papers),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Updated {changed_chunks} chunks across {len(changed_papers)} papers')
    print(f'Report: {REPORT_PATH}')
    print('FAISS index was not modified.')


if __name__ == '__main__':
    main()

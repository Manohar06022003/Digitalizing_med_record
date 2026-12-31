"""
RAG (Retrieval-Augmented Generation) pipeline for MedLegal Records.

Pipeline stages:
1. Ingestion: Extract text (PDF / DOCX / TXT) -> overlapping chunks -> ChromaDB vectors
   tagged with {user_id, record_id, title}.
2. Retrieval: Query ChromaDB with strict metadata filtering (user_id == request.user.id)
   so each user can only query their own medical records.
3. Generation: Inject Top-K retrieved chunks into a strict grounded prompt and call
   the Google Gemini API (or return a local retrieval preview if GEMINI_API_KEY is unset).
"""

import os
import re
import logging
from typing import Dict, List, Any

import requests
from django.conf import settings

logger = logging.getLogger(__name__)

_chroma_collection = None

SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md', '.csv'}


def _get_collection():
    """Return a persistent ChromaDB collection using cosine similarity."""
    global _chroma_collection
    if _chroma_collection is None:
        import chromadb

        os.makedirs(settings.CHROMA_DB_DIR, exist_ok=True)
        client = chromadb.PersistentClient(path=settings.CHROMA_DB_DIR)
        _chroma_collection = client.get_or_create_collection(
            name='medical_records',
            metadata={'hnsw:space': 'cosine'},
        )
    return _chroma_collection


def extract_text_from_file(file_path: str) -> str:
    """Extract plain text from PDF, DOCX, or UTF-8 text files."""
    if not file_path or not os.path.exists(file_path):
        return ''

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return ''

    try:
        if ext == '.pdf':
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            pages = [(page.extract_text() or '').strip() for page in reader.pages]
            return '\n\n'.join(p for p in pages if p)

        if ext == '.docx':
            from docx import Document

            doc = Document(file_path)
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            return '\n\n'.join(paragraphs)

        # Plain text formats (.txt, .md, .csv)
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read().strip()
    except Exception as exc:
        logger.warning('Failed to extract text from %s: %s', file_path, exc)
        return ''


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks while respecting sentence/word boundaries.
    Overlap prevents key medical details from being cut in half across boundaries.
    """
    cleaned = re.sub(r'\s+', ' ', (text or '')).strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to break on a sentence boundary or whitespace near the end
        if end < text_len:
            boundary = cleaned.rfind('. ', start + int(chunk_size * 0.5), end)
            if boundary != -1:
                end = boundary + 1
            else:
                space_idx = cleaned.rfind(' ', start + int(chunk_size * 0.5), end)
                if space_idx != -1:
                    end = space_idx

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def delete_record_chunks(record_id: int) -> None:
    """Remove all vector chunks belonging to a deleted medical record."""
    try:
        collection = _get_collection()
        collection.delete(where={'record_id': int(record_id)})
    except Exception as exc:
        logger.warning('Could not delete chunks for record %s: %s', record_id, exc)


def index_record(record) -> Dict[str, Any]:
    """
    Ingest a Django Record instance into ChromaDB.
    Returns status metadata including how many chunks were indexed.
    """
    file_path = getattr(record.file, 'path', '')
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            'chunks_indexed': 0,
            'status': 'unsupported_type',
            'message': f'File saved, but RAG indexing supports PDF, DOCX, and TXT files (got {ext or "unknown"}).',
        }

    text = extract_text_from_file(file_path)
    if not text:
        return {
            'chunks_indexed': 0,
            'status': 'no_text',
            'message': 'File saved, but no selectable text was found to index (scanned image PDFs need OCR).',
        }

    chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)
    if not chunks:
        return {
            'chunks_indexed': 0,
            'status': 'no_chunks',
            'message': 'File saved, but no text chunks could be created.',
        }

    collection = _get_collection()
    # Remove any prior chunks for this record before upserting
    delete_record_chunks(record.id)

    ids = [f'record_{record.id}_chunk_{idx}' for idx in range(len(chunks))]
    metadatas = [
        {
            'user_id': int(record.user_id),
            'record_id': int(record.id),
            'title': str(record.title),
            'chunk_index': idx,
        }
        for idx in range(len(chunks))
    ]

    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return {
        'chunks_indexed': len(chunks),
        'status': 'indexed',
        'message': f'Indexed {len(chunks)} searchable chunk(s) into Med AI.',
    }


def retrieve_relevant_chunks(user_id: int, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """
    Retrieve Top-K most relevant chunks strictly filtered by user_id
    to enforce per-user privacy and access control.
    """
    collection = _get_collection()

    # Check how many chunks belong to this user before querying
    existing = collection.get(where={'user_id': int(user_id)}, include=[])
    user_chunk_count = len(existing.get('ids', []))
    if user_chunk_count == 0:
        return []

    n_results = min(top_k, user_chunk_count)
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where={'user_id': int(user_id)},
        include=['documents', 'metadatas', 'distances'],
    )

    documents = (results.get('documents') or [[]])[0]
    metadatas = (results.get('metadatas') or [[]])[0]
    distances = (results.get('distances') or [[]])[0]

    retrieved: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        retrieved.append(
            {
                'text': doc,
                'title': meta.get('title', 'Untitled Record'),
                'record_id': meta.get('record_id'),
                'chunk_index': meta.get('chunk_index', 0),
                'distance': round(float(dist), 4) if dist is not None else None,
            }
        )
    return retrieved


def call_gemini_rag(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Call Google Gemini REST API with strict RAG grounding instructions."""
    api_key = getattr(settings, 'GEMINI_API_KEY', '').strip()
    model = getattr(settings, 'GEMINI_MODEL', 'gemini-2.5-flash').strip() or 'gemini-2.5-flash'

    context_blocks = [
        f"[Source: {c['title']} | Chunk #{c['chunk_index'] + 1}]\n{c['text']}"
        for c in chunks
    ]
    context_text = '\n\n---\n\n'.join(context_blocks)

    system_prompt = (
        'You are Med AI, a careful assistant for a Medical Legal Records platform. '
        'Answer the user question ONLY using the provided excerpts from their uploaded records. '
        'Always mention the source record title when referencing a fact. '
        'If the answer is not clearly present in the provided excerpts, say: '
        '"I could not find that information in your uploaded records." '
        'Never invent diagnoses, medications, or dates.'
    )

    user_prompt = (
        f'UPLOADED MEDICAL RECORD EXCERPTS:\n{context_text}\n\n'
        f'USER QUESTION:\n{question}'
    )

    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    payload = {
        'system_instruction': {
            'parts': [{'text': system_prompt}],
        },
        'contents': [
            {
                'role': 'user',
                'parts': [{'text': user_prompt}],
            }
        ],
        'generationConfig': {
            'temperature': 0.2,
            'maxOutputTokens': 600,
        },
    }

    resp = requests.post(
        url,
        params={'key': api_key},
        headers={'Content-Type': 'application/json'},
        json=payload,
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get('candidates') or []
    if not candidates:
        return 'I could not generate a response from Gemini for this query.'

    parts = candidates[0].get('content', {}).get('parts', [])
    text_parts = [p.get('text', '') for p in parts if p.get('text')]
    return '\n'.join(text_parts).strip() or 'I could not generate a response.'


def answer_user_question(user_id: int, question: str) -> Dict[str, Any]:
    """End-to-end RAG query handler for a logged-in user."""
    cleaned_q = (question or '').strip()
    if not cleaned_q:
        return {
            'reply': 'Please enter a question about your uploaded records.',
            'sources': [],
            'chunks_used': 0,
            'mode': 'empty',
        }

    chunks = retrieve_relevant_chunks(user_id=user_id, query=cleaned_q, top_k=4)
    if not chunks:
        return {
            'reply': (
                'I do not have any indexed medical records for your account yet. '
                'Please upload a PDF, DOCX, or TXT record first, then ask me about it!'
            ),
            'sources': [],
            'chunks_used': 0,
            'mode': 'no_records',
        }

    # Deduplicate source titles while preserving relevance order
    sources: List[str] = []
    for chunk in chunks:
        title = chunk['title']
        if title not in sources:
            sources.append(title)

    api_key = getattr(settings, 'GEMINI_API_KEY', '').strip()
    if not api_key:
        top_excerpt = chunks[0]['text'][:320]
        return {
            'reply': (
                f'Found relevant info in "{chunks[0]["title"]}":\n'
                f'"{top_excerpt}..."\n\n'
                '(Tip: Add your free GEMINI_API_KEY in digital_records/.env to enable full Gemini AI answers.)'
            ),
            'sources': sources,
            'chunks_used': len(chunks),
            'mode': 'retrieval_preview',
        }

    try:
        answer = call_gemini_rag(cleaned_q, chunks)
        return {
            'reply': answer,
            'sources': sources,
            'chunks_used': len(chunks),
            'mode': 'gemini_rag',
        }
    except Exception as exc:
        logger.error('Gemini RAG call failed: %s', exc)
        return {
            'reply': (
                'I retrieved your relevant records, but the Gemini API request failed. '
                'Please verify your GEMINI_API_KEY and internet connection.'
            ),
            'sources': sources,
            'chunks_used': len(chunks),
            'mode': 'gemini_error',
        }

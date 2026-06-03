"""
PDF ingestion, chunking, embedding and cosine search.

PyMuPDF for text extraction, sentence-transformers for embeddings,
and PyTorch (CPU) for similarity scoring.
"""

import json
import os
import re
import textwrap
from pathlib import Path
from typing import List, Dict

import fitz
import torch
from sentence_transformers import SentenceTransformer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
INDEX_DIR = Path(__file__).parent / ".rag_index"


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text("text")
        if text.strip():
            pages.append({"page": page_num + 1, "text": text.strip()})
    doc.close()
    return pages


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    chunks: List[Dict] = []
    chunk_id = 0
    for page_info in pages:
        page_num = page_info["page"]
        text = _clean(page_info["text"])
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            if end < len(text):
                for sep in [".\n", ". ", "\n", " "]:
                    last_sep = chunk_text.rfind(sep)
                    if last_sep > chunk_size // 2:
                        chunk_text = chunk_text[: last_sep + len(sep)]
                        end = start + len(chunk_text)
                        break

            chunks.append({
                "id": chunk_id,
                "page": page_num,
                "text": chunk_text.strip(),
                "start_char": start,
                "end_char": end,
            })
            chunk_id += 1
            start = end - overlap

    return chunks


class RAGIndex:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        print(f"Loading embedding model '{model_name}' on CPU")
        self.model = SentenceTransformer(model_name, device="cpu")
        self.chunks: List[Dict] = []
        self.embeddings: torch.Tensor | None = None

    def build_from_pdf(self, pdf_path: str) -> int:
        print(f"Extracting text from '{pdf_path}'")
        pages = extract_text_from_pdf(pdf_path)
        print(f"Extracted {len(pages)} pages")

        self.chunks = chunk_pages(pages)
        print(f"Created {len(self.chunks)} chunks")

        texts = [c["text"] for c in self.chunks]
        print("Generating embeddings")
        emb = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=True,
            device="cpu",
            batch_size=32,
        )
        self.embeddings = emb.to(DEVICE).float()
        print(f"Embeddings shape: {tuple(self.embeddings.shape)}")
        return len(self.chunks)

    def save(self, directory: Path = INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.embeddings, directory / "embeddings.pt")
        with open(directory / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)
        print(f"Index saved to {directory}")

    def load(self, directory: Path = INDEX_DIR) -> bool:
        emb_path = directory / "embeddings.pt"
        chunks_path = directory / "chunks.json"
        if not emb_path.exists() or not chunks_path.exists():
            return False
        self.embeddings = torch.load(emb_path, map_location=DEVICE, weights_only=True).float()
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        print(f"Loaded index ({len(self.chunks)} chunks) from {directory}")
        return True

    @torch.inference_mode()
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.embeddings is None or not self.chunks:
            return []

        q_emb = self.model.encode(
            [query],
            convert_to_tensor=True,
            normalize_embeddings=True,
            device="cpu",
        ).to(DEVICE).float()

        scores = torch.matmul(self.embeddings, q_emb.T).squeeze(1)

        k = min(top_k, scores.shape[0])
        top_scores, top_indices = torch.topk(scores, k=k)

        results: List[Dict] = []
        for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
        return results


if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "RBI_GradeB_2026_Core_Compendium.pdf"
    idx = RAGIndex()
    if not idx.load():
        idx.build_from_pdf(pdf)
        idx.save()

    while True:
        q = input("\nQuery (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        for r in idx.search(q, top_k=3):
            print(f"\nPage {r['page']} | Score {r['score']:.4f}")
            print(textwrap.shorten(r["text"], width=300, placeholder=" ..."))

"""Document retrieval system using TF-IDF for RAG."""
import os
import re
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentChunk:
    """Represents a document chunk with metadata."""
    
    def __init__(self, content: str, source: str, chunk_id: str):
        self.content = content
        self.source = source
        self.chunk_id = chunk_id
    
    def __repr__(self):
        return f"DocumentChunk(id={self.chunk_id}, source={self.source})"


class DocumentRetriever:
    """TF-IDF based document retriever for RAG."""
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = docs_dir
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=1000
        )
        self.tfidf_matrix = None
        self._load_and_chunk_documents()
    
    def _load_and_chunk_documents(self):
        """Load all markdown files and split into chunks."""
        if not os.path.exists(self.docs_dir):
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")
        
        for filename in os.listdir(self.docs_dir):
            if filename.endswith('.md'):
                filepath = os.path.join(self.docs_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Split by headers and paragraphs
                chunks = self._chunk_document(content, filename)
                self.chunks.extend(chunks)
        
        if not self.chunks:
            raise ValueError("No document chunks found!")
        
        # Build TF-IDF matrix
        chunk_texts = [chunk.content for chunk in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(chunk_texts)
    
    def _chunk_document(self, content: str, filename: str) -> List[DocumentChunk]:
        """Split document into semantic chunks."""
        chunks = []
        source_name = filename.replace('.md', '')
        
        # Split by markdown headers or double newlines
        sections = re.split(r'\n#{1,3}\s+', content)
        
        chunk_idx = 0
        for section in sections:
            section = section.strip()
            if len(section) < 20:  # Skip very short sections
                continue
            
            # Further split long sections into paragraphs
            paragraphs = section.split('\n\n')
            for para in paragraphs:
                para = para.strip()
                if len(para) >= 20:
                    chunk_id = f"{source_name}::chunk{chunk_idx}"
                    chunks.append(DocumentChunk(para, source_name, chunk_id))
                    chunk_idx += 1
        
        return chunks
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant document chunks.
        
        Returns:
            List of dicts with keys: chunk_id, content, source, score
        """
        if not self.chunks:
            return []
        
        # Transform query
        query_vec = self.vectorizer.transform([query])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "source": chunk.source,
                "score": float(similarities[idx])
            })
        
        return results
    
    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Get all document chunks with metadata."""
        return [
            {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "source": chunk.source
            }
            for chunk in self.chunks
        ]

import os
import re
import pickle
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import logging

import pandas as pd
import numpy as np
import fitz
from pypdf import PdfReader
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics.pairwise import cosine_similarity
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    chunk_size: int = 3000
    chunk_overlap: int = 600
    min_chunk_length: int = 600
    embedding_model: str = "intfloat/multilingual-e5-large"
    top_k: int = 5
    duplicate_threshold: float = 0.90
    llm_model: str = "Qwen/Qwen3-32B"
    hf_token: str = "<your_hf_token>"
    load_in_8bit: bool = True
    device_map: str = "auto"
    cache_dir: str = "cache"
    use_cache: bool = True
    think_mode: bool = True
    max_new_tokens: int = 1024
    thinking_separator_token: int = 151668
    system_prompt: str = """Ты — AI-ассистент компании Scala-r, эксперт по её продукции, решениям и технической документации.
Используй только достоверную информацию из предоставленного контекста. Пользователь не видит контекст, так что тебе не нужно его описывать.
Если вопрос выходит за рамки знаний о Scala-r, devops, или нет уверенности в ответе — честно сообщи об этом.
Контекст:
{context}
Вопрос пользователя:
{query}
"""
    pdf_dir: str = "pdf_files"
    output_dir: str = "output"

    def __post_init__(self):
        Path(self.cache_dir).mkdir(exist_ok=True)
        Path(self.output_dir).mkdir(exist_ok=True)

class RAGSystem:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.embedding_model = None
        self.llm_model = None
        self.tokenizer = None
        self.index = None
        self.chunks_df = None
        logger.info("Инициализирована RAG система")
        if not self.load_knowledge_base():
            logger.info("База знаний не найдена, строим...")
            self.build_knowledge_base()
        else:
            logger.info("База знаний загружена из сохраненных файлов")

    def _get_cache_path(self, cache_type: str, identifier: str) -> Path:
        cache_hash = hashlib.md5(identifier.encode()).hexdigest()
        return Path(self.config.cache_dir) / f"{cache_type}_{cache_hash}.pkl"

    def _save_to_cache(self, cache_type: str, identifier: str, data: Any):
        """Сохранение данных в кэш"""
        if not self.config.use_cache:
            return
        path = self._get_cache_path(cache_type, identifier)
        try:
            with open(path, 'wb') as f:
                pickle.dump(data, f)
        except (IOError, OSError, pickle.PickleError) as e:
            logger.warning(f"Не удалось сохранить в кэш: {e}")

    def _load_from_cache(self, cache_type: str, identifier: str) -> Optional[Any]:
        """Загрузка данных из кэша"""
        if not self.config.use_cache:
            return None
        path = self._get_cache_path(cache_type, identifier)
        if not path.exists():
            return None
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except (IOError, OSError, pickle.PickleError) as e:
            logger.warning(f"Не удалось загрузить из кэша: {e}")
            return None

    def _clean_text(self, text: str) -> str:
        """Очистка текста от лишних пробелов и переносов строк"""
        t = text.replace('\r', '\n')
        t = re.sub(r'-\s*\n', '', t)
        t = re.sub(r'[ \t]+', ' ', t)
        t = re.sub(r'\n{3,}', '\n\n', t)
        return t.strip()

    def extract_text_with_structure(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Извлечение текста из PDF с кэшированием"""
        identifier = f"{Path(pdf_path).name}_{os.path.getmtime(pdf_path)}"
        cached = self._load_from_cache("pdf_text", identifier)
        if cached:
            return cached
        try:
            doc = fitz.open(pdf_path)
            pages = []
            for i in range(len(doc)):
                txt = doc[i].get_text()
                cl = self._clean_text(txt)
                if len(cl) >= self.config.min_chunk_length:
                    pages.append({'page_num': i+1, 'text': cl})
            doc.close()
            self._save_to_cache("pdf_text", identifier, pages)
            return pages
        except Exception as e:
            logger.error(f"Ошибка извлечения текста из PDF {pdf_path}: {e}")
            return []

    def process_pdf_files(self, pdf_dir: Optional[str] = None) -> pd.DataFrame:
        """Обработка всех PDF файлов в директории с кэшированием"""
        pdf_dir = pdf_dir or self.config.pdf_dir
        identifier = f"{pdf_dir}_{hashlib.md5(str(os.listdir(pdf_dir)).encode()).hexdigest()}"
        cached = self._load_from_cache("processed_pdfs", identifier)
        if isinstance(cached, pd.DataFrame):
            return cached
        records = []
        for fname in os.listdir(pdf_dir):
            if not fname.lower().endswith('.pdf'):
                continue
            path = os.path.join(pdf_dir, fname)
            try:
                reader = PdfReader(path)
                meta = reader.metadata
                title = meta.title if meta and meta.title else fname
                for page in self.extract_text_with_structure(path):
                    records.append({
                        'filename': fname,
                        'title': title,
                        'page': page['page_num'],
                        'text': page['text']
                    })
            except Exception as e:
                logger.error(f"Ошибка обработки файла {fname}: {e}")
                continue
        df = pd.DataFrame(records)
        self._save_to_cache("processed_pdfs", identifier, df)
        return df

    def chunk_text(self, text: str, chunk_size=None, overlap=None) -> List[str]:
        """Разбивка текста на чанки с накладывающимися участками"""
        cs = chunk_size or self.config.chunk_size
        ov = overlap or self.config.chunk_overlap
        tokens = text.split()
        chunks = []
        step = cs - ov
        
        for i in range(0, len(tokens), step):
            chunk_tokens = tokens[i:i+cs]
            chunks.append(" ".join(chunk_tokens))
            if i+cs >= len(tokens):
                break
        return chunks

    def extract_section_title(self, text: str) -> Optional[str]:
        """Извлечение заголовка секции из текста"""
        patterns = [r'^\s*(\d+\.\s+[A-ZА-Я].*?)$', r'^\s*([A-ZА-Я][A-ZА-Яa-zа-я\s]+)$']
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            if matches:
                return matches[0].strip()
        return None

    def create_chunks_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создание DataFrame с чанками текста с кэшированием"""
        identifier = hashlib.md5(str(df.values.tobytes()).encode()).hexdigest()
        cached = self._load_from_cache("chunks_df", identifier)
        if isinstance(cached, pd.DataFrame):
            return cached
        
        data = []
        for _, row in df.iterrows():
            chunks = self.chunk_text(row['text'])
            for idx, chunk in enumerate(chunks):
                data.append({
                    'filename': row['filename'],
                    'title': row['title'],
                    'page': row['page'],
                    'chunk_id': idx,
                    'text': chunk
                })
        
        cdf = pd.DataFrame(data)
        cdf['section_title'] = cdf['text'].apply(self.extract_section_title)
        self._save_to_cache("chunks_df", identifier, cdf)
        return cdf

    def load_embedding_model(self) -> SentenceTransformer:
        """Загрузка модели эмбеддингов (ленивая загрузка)"""
        if not self.embedding_model:
            self.embedding_model = SentenceTransformer(self.config.embedding_model)
        return self.embedding_model

    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Создание эмбеддингов для текстов с кэшированием"""
        identifier = hashlib.md5("".join(texts).encode()).hexdigest()
        cached = self._load_from_cache("embeddings", identifier)
        if isinstance(cached, np.ndarray):
            return cached
        model = self.load_embedding_model()
        embeddings = model.encode(texts, show_progress_bar=True)
        self._save_to_cache("embeddings", identifier, embeddings)
        return embeddings

    def dedupe_chunks(self, embeddings: np.ndarray) -> List[int]:
        """Удаление дубликатов чанков на основе косинусного сходства"""
        threshold = self.config.duplicate_threshold
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-8)
        
        keep, removed = [], set()
        for i in range(len(normalized)):
            if i in removed:
                continue
            keep.append(i)
            similarities = cosine_similarity(normalized[i:i+1], normalized[i+1:])[0]
            for dup in np.where(similarities >= threshold)[0]:
                removed.add(i+1+dup)
        
        logger.info(f"Оставлено {len(keep)} чанков из {len(embeddings)} после дедупликации")
        return keep

    def create_vector_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Создание FAISS индекса для быстрого поиска похожих векторов"""
        embeddings_f32 = embeddings.astype('float32')
        faiss.normalize_L2(embeddings_f32)
        index = faiss.IndexFlatIP(embeddings_f32.shape[1])
        index.add(embeddings_f32)
        return index

    def build_knowledge_base(self, pdf_dir: Optional[str] = None, save_artifacts: bool = True):
        """Построение базы знаний: обработка PDF, создание чанков, эмбеддингов и индекса"""
        df = self.process_pdf_files(pdf_dir)
        self.chunks_df = self.create_chunks_dataframe(df)
        
        texts = self.chunks_df['text'].tolist()
        embeddings = self.create_embeddings(texts)
        keep = self.dedupe_chunks(embeddings)
        
        df_unique = self.chunks_df.iloc[keep].reset_index(drop=True)
        embeddings_unique = embeddings[keep]
        
        self.chunks_df = df_unique
        self.chunks_df['embedding_id'] = list(range(len(df_unique)))
        self.index = self.create_vector_index(embeddings_unique)
        
        if save_artifacts:
            Path(self.config.output_dir).mkdir(exist_ok=True)
            faiss.write_index(self.index, str(Path(self.config.output_dir)/"faiss_index.bin"))
            self.chunks_df.to_csv(Path(self.config.output_dir)/"chunked_text_with_embedding_ids.csv", index=False)
        
        return self.chunks_df, self.index

    def load_knowledge_base(self) -> bool:
        """Загрузка базы знаний из сохраненных файлов"""
        try:
            index_path = Path(self.config.output_dir)/"faiss_index.bin"
            df_path = Path(self.config.output_dir)/"chunked_text_with_embedding_ids.csv"
            
            if not index_path.exists() or not df_path.exists():
                return False
            
            self.index = faiss.read_index(str(index_path))
            self.chunks_df = pd.read_csv(df_path)
            return True
        except Exception as e:
            logger.error(f"Ошибка загрузки базы знаний: {e}")
            return False

    def return_question(self, query: str, context: str) -> List[Dict[str, str]]:
        """Форматирование промпта с контекстом и запросом"""
        prompt = self.config.system_prompt.format(context=context, query=query)
        return [{"role": "user", "content": prompt}]

    def load_llm_model(self):
        """Загрузка LLM модели с квантованием (ленивая загрузка)"""
        if not self.llm_model:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.llm_model, 
                token=self.config.hf_token
            )
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model,
                torch_dtype=torch.float16,
                load_in_8bit=self.config.load_in_8bit,
                device_map=self.config.device_map,
                token=self.config.hf_token,
                attn_implementation="flash_attention_2"
            )

    def generate_response(self, query: str, context_docs: List[Dict[str, Any]]) -> Dict[str, str]:
        """Генерация ответа с использованием LLM и контекста"""
        self.load_llm_model()
        context = "\n\n".join(doc['text'] for doc in context_docs)
        messages = self.return_question(query, context)
        
        inputs = self.tokenizer(messages[0]['content'], return_tensors="pt").to(self.llm_model.device)
        outputs = self.llm_model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        
        # Декодируем только новые токены (исключая вход)
        new_tokens = outputs[0][inputs.input_ids.shape[-1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        return {"content": text, "thinking": ""}

    def search_similar_documents(self, query_text: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Поиск похожих документов в векторной базе"""
        top_k = top_k or self.config.top_k
        model = self.load_embedding_model()
        
        # Создаем эмбеддинг запроса
        query_embedding = model.encode([query_text])[0].astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        
        # Поиск по FAISS индексу
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for idx in indices[0]:
            row = self.chunks_df.iloc[idx]
            results.append({
                "text": row['text'],
                "metadata": {
                    "filename": row['filename'],
                    "page": row['page'],
                    "section_title": row.get('section_title', '')
                }
            })
        
        return results

    def process_query(self, query: str, verbose: bool = True) -> Dict[str, Any]:
        """Основной метод обработки запроса: поиск релевантных документов и генерация ответа"""
        # Удаляем флаги /no_think или /think из запроса
        if "/" in query:
            query = query.split("/")[0]
        
        if verbose:
            logger.info(f"Обработка запроса: {query}")
        
        # Поиск релевантных документов
        logger.info("Поиск релевантных документов...")
        docs = self.search_similar_documents(query)
        
        if verbose:
            logger.info("Найденные релевантные документы:")
            for i, doc in enumerate(docs):
                logger.info(f"{i+1}. {doc['metadata']}")
        
        # Генерация ответа
        logger.info("Генерация ответа...")
        resp = self.generate_response(query, docs)
        
        # Формирование списка источников
        sources = [
            {
                "file": doc['metadata']['filename'],
                "page": doc['metadata']['page'],
                "section": doc['metadata']['section_title']
            }
            for doc in docs
        ]
        
        return {
            "query": query,
            "answer": resp["content"],
            "thinking": resp["thinking"],
            "sources": sources,
            "relevant_docs": docs
        }

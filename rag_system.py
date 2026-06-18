import os
import json
import pickle
import re
from typing import List, Dict, Any
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from neo4j import GraphDatabase
from rank_bm25 import BM25Okapi
import chromadb
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

class PubMedMedicalRAGSystemV2:
    def __init__(self, storage_dir="./medical_rag_storage"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        
        # โหลดตัวแปลงสัญญาณภาษาและการจัดอันดับโมเดล MedCPT
        self.article_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
        self.article_model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder")
        self.query_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.query_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.cross_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
        self.cross_model = AutoModelForSequenceClassification.from_pretrained("ncbi/MedCPT-Cross-Encoder")
        
        # ตั้งค่า LLM และ Text Splitter
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, api_key=os.getenv("GOOGLE_API_KEY"))
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
        
        # ตั้งค่า ChromaDB Persistent Client
        self.chroma_client = chromadb.PersistentClient(path=os.path.join(self.storage_dir, "chroma"))
        self.vector_collection = self.chroma_client.get_or_create_collection(name="child_chunks")
        self.parent_collection = self.chroma_client.get_or_create_collection(name="parent_documents")
        
        # ตั้งค่ากราฟเน็ตเวิร์ก Neo4j
        self.neo4j_driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"), 
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password"))
        )

    def close(self):
        self.neo4j_driver.close()

    def _get_article_embedding(self, text: str) -> List[float]:
        with torch.no_grad():
            encoded = self.article_tokenizer(text, truncation=True, padding=True, return_tensors='pt', max_length=512)
            outputs = self.article_model(**encoded)
            return outputs.last_hidden_state[:, 0, :].numpy()[0].tolist()

    def _get_query_embedding(self, text: str) -> List[float]:
        with torch.no_grad():
            encoded = self.query_tokenizer(text, truncation=True, padding=True, return_tensors='pt', max_length=512)
            outputs = self.query_model(**encoded)
            return outputs.last_hidden_state[:, 0, :].numpy()[0].tolist()

    def contextual_enrichment(self, title: str, abstract: str) -> str:
        prompt = ChatPromptTemplate.from_template(
            "คุณเป็นเภสัชกรและนักวิจัยทางการแพทย์ ช่วยสรุปบริบทสั้นๆ (2-3 ประโยค) "
            "เกี่ยวกับงานวิจัยชิ้นนี้ โดยระบุสาระสำคัญ วัตถุประสงค์ หรือตัวยาหลักที่ศึกษา:\n\n"
            "Title: {title}\nAbstract: {abstract}"
        )
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"title": title, "abstract": abstract})

    def extract_and_load_graph(self, text: str):
        # 💡 เพิ่มคำสั่งควบคุมเรื่องรูปแบบคำ (Singular/Title Case) เข้าไปใน Prompt ของ Gemini โดยตรง
        prompt = ChatPromptTemplate.from_template(
            "จากเนื้อหางานวิจัยทางการแพทย์ต่อไปนี้ ช่วยสกัดความสัมพันธ์ในรูปแบบ JSON list "
            "เพื่อบันทึกเป็นองค์ความรู้ทางการแพทย์ เช่น (Drug)-[TREATS]->(Disease)\n"
            "ข้อกำหนดสำคัญ:\n"
            "1. ให้ใช้คำนามในรูปเอกพจน์เสมอ (Singular form)\n"
            "2. สกัดคำศัพท์ให้เป็นมาตรฐานเดียวกัน เพื่อไม่ให้โหนดแตกตัวซ้ำซ้อน\n"
            "ส่งกลับเฉพาะโครงสร้าง JSON อาเรย์ในรูปแบบนี้เท่านั้น: "
            "[{{\"source\": \"EntityA\", \"relation\": \"RELATION_TYPE\", \"target\": \"EntityB\"}}]\n\n"
            "เนื้อหา: {text}"
        )
        chain = prompt | self.llm | StrOutputParser()
        
        # 🛠️ ฟังก์ชันย่อยสำหรับทำ Dynamic Case & Plural Normalization ป้องกันโหนดซ้ำข้ามเคส
        def _dynamic_normalize(name_string: str) -> str:
            if not name_string:
                return ""
            # เคลียร์ Space และปรับเป็นพิมพ์เล็กทั้งหมดเพื่อหารอยซ้ำ
            cleaned = " ".join(name_string.strip().split()).lower()
            # ตัดท้ายคำกรณีพหูพจน์ขั้นพื้นฐาน (เช่น levels -> level, deficiencies -> deficiency)
            cleaned = re.sub(r'ies\b', 'y', cleaned)
            cleaned = re.sub(r's\b', '', cleaned)
            # ส่งกลับในรูปแบบ Title Case เพื่อให้โหนดบนหน้าจอ Neo4j ดูเป็นระเบียบสวยงาม
            return cleaned.title()

        try:
            res = chain.invoke({"text": text})
            clean_res = res.replace("```json", "").replace("```", "").strip()
            relations = json.loads(clean_res)
            
            with self.neo4j_driver.session() as session:
                for rel in relations:
                    # นำชื่อ Source และ Target มาผ่านกระบวนการล้าง Case และ Space ก่อนยิงเข้า DB
                    normalized_source = _dynamic_normalize(rel['source'])
                    normalized_target = _dynamic_normalize(rel['target'])
                    
                    # คัดกรองชื่อความสัมพันธ์ (Relation) ให้อยู่ในรูปตัวพิมพ์ใหญ่ UPPER_CASE เสมอตามระบบ Graph
                    normalized_relation = " ".join(rel['relation'].strip().split()).upper().replace(" ", "_")
                    
                    if not normalized_source or not normalized_target or not normalized_relation:
                        continue
                        
                    query = (
                        "MERGE (s:MedicalEntity {name: $source}) "
                        "MERGE (t:MedicalEntity {name: $target}) "
                        f"MERGE (s)-[:{normalized_relation}]->(t)"
                    )
                    session.run(query, source=normalized_source, target=normalized_target)
        except Exception as e:
            print(f"⚠️ Graph Extraction/Ingestion skipped due to error: {str(e)}")
            pass

    def ingest_pubmed_article(self, pmid: str, title: str, abstract: str, metadata: Dict[str, Any]):
        """นำข้อมูลเข้าสู่ฐานข้อมูล (Chroma Vector DB + Neo4j Graph DB)"""
        parent_id = f"pmid_{pmid}"
        
        # ตรวจสอบก่อนว่าเคย Ingest เอกสารชิ้นนี้ไปแล้วหรือยัง เพื่อลดการทำงานซ้ำซ้อน
        exists = self.parent_collection.get(ids=[parent_id])
        if exists and exists['ids']:
            return

        summary_context = self.contextual_enrichment(title, abstract)
        full_parent_content = f"Title: {title}\nContext: {summary_context}\n\nAbstract: {abstract}"
        
        metadata["pmid"] = pmid
        metadata["title"] = title
        
        self.parent_collection.upsert(ids=[parent_id], documents=[full_parent_content], metadatas=[metadata])
        child_chunks = self.text_splitter.split_text(full_parent_content)
        
        for idx, chunk_text in enumerate(child_chunks):
            child_id = f"{parent_id}_chunk_{idx}"
            vector = self._get_article_embedding(chunk_text)
            
            self.vector_collection.upsert(
                ids=[child_id],
                embeddings=[vector],
                documents=[chunk_text],
                metadatas=[metadata]
            )
        self.extract_and_load_graph(abstract)

    def hybrid_retrieval(self, query: str, metadata_filter: Dict[str, Any] = None, top_k: int = 5) -> List[Dict[str, Any]]:
        query_vector = self._get_query_embedding(query)
        chroma_where = metadata_filter if metadata_filter else {}
        
        vector_raw = self.vector_collection.query(
            query_embeddings=[query_vector],
            n_results=top_k * 2,
            where=chroma_where
        )
        
        vector_results = []
        if vector_raw and vector_raw['ids'] and len(vector_raw['ids'][0]) > 0:
            for i in range(len(vector_raw['ids'][0])):
                item = {
                    'id': vector_raw['ids'][0][i],
                    'parent_id': vector_raw['ids'][0][i].split("_chunk_")[0],
                    'text': vector_raw['documents'][0][i],
                    'metadata': vector_raw['metadatas'][0][i]
                }
                vector_results.append((item, 1.0 / (i + 1)))

        if not vector_results:
            return []

        # สร้าง BM25 บนคลังย่อยแบบ On-demand เพื่อให้เสถียรกับการโหลดหน้าเว็บสลับไปมา
        all_chroma_docs = self.vector_collection.get()
        bm25_results = []
        if all_chroma_docs and all_chroma_docs['documents']:
            tokenized_corpus = [doc.lower().split(" ") for doc in all_chroma_docs['documents']]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = query.lower().split(" ")
            bm25_scores = bm25.get_scores(tokenized_query)
            
            for idx, doc_id in enumerate(all_chroma_docs['ids']):
                match_filter = True
                if metadata_filter:
                    for k, v in metadata_filter.items():
                        if all_chroma_docs['metadatas'][idx].get(k) != v:
                            match_filter = False
                
                if match_filter:
                    item = {
                        'id': doc_id,
                        'parent_id': doc_id.split("_chunk_")[0],
                        'text': all_chroma_docs['documents'][idx],
                        'metadata': all_chroma_docs['metadatas'][idx]
                    }
                    if idx < len(bm25_scores):
                        bm25_results.append((item, bm25_scores[idx]))
            bm25_results.sort(key=lambda x: x[1], reverse=True)

        # ขุดคุ้ยระบบกราฟ Neo4j
        graph_connections = []
        try:
            with self.neo4j_driver.session() as session:
                cypher = (
                    "MATCH (s:MedicalEntity)-[r]->(t:MedicalEntity) "
                    "WHERE s.name CONTAINS $keyword OR t.name CONTAINS $keyword "
                    "RETURN s.name AS src, type(r) AS rel, t.name AS tgt LIMIT 5"
                )
                first_keyword = query.replace("ยา ", "").replace("โรค ", "").split(" ")[0]
                result = session.run(cypher, keyword=first_keyword)
                for record in result:
                    graph_connections.append(f"({record['src']})-[{record['rel']}]->({record['tgt']})")
        except Exception:
            pass

        # ผสมคะแนนด้วยสูตร RRF
        rrf_scores = {}
        smoothing = 60
        def compute_rrf(results_list):
            for rank, (item, _) in enumerate(results_list):
                c_id = item['id']
                if c_id not in rrf_scores:
                    rrf_scores[c_id] = {"item": item, "score": 0.0}
                rrf_scores[c_id]["score"] += 1.0 / (rank + 1 + smoothing)

        compute_rrf(vector_results[:top_k * 2])
        compute_rrf(bm25_results[:top_k * 2])
        
        sorted_rrf_items = sorted(rrf_scores.values(), key=lambda x: x['score'], reverse=True)
        final_chunks = [res['item'] for res in sorted_rrf_items[:top_k]]
        
        if final_chunks and graph_connections:
            final_chunks[0]['graph_context'] = "\n".join(graph_connections)
            
        return final_chunks

    def neural_reranking(self, query: str, child_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not child_chunks:
            return []
        pairs = [[query, chunk['text']] for chunk in child_chunks]
        with torch.no_grad():
            encoded = self.cross_tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
            outputs = self.cross_model(**encoded)
            logits = outputs.logits.squeeze(-1)
            scores = logits.numpy() if len(pairs) > 1 else np.array([logits.item()])
            
        for idx, score in enumerate(scores):
            child_chunks[idx]['rerank_score'] = float(score)
            
        child_chunks.sort(key=lambda x: x['rerank_score'], reverse=True)
        return child_chunks

    def generate_answer(self, query: str, filtered_metadata: Dict[str, Any] = None) -> str:
        child_results = self.hybrid_retrieval(query, metadata_filter=filtered_metadata, top_k=5)
        reranked_results = self.neural_reranking(query, child_results)
        
        if not reranked_results:
            return "ระบบไม่พบรายงานวิจัยทางการแพทย์ที่เกี่ยวข้องในระบบขณะนี้"
            
        if reranked_results[0]['rerank_score'] < -2.5: 
            return f"ระบบตัดสินใจระงับการตอบคำถามเพื่อความปลอดภัยเนื่องจากหลักฐานมีความเกี่ยวข้องต่ำเกินไป"

        seen_parent_ids = set()
        reconstructed_pubmed_texts = []
        citations_list = []
        
        for chunk in reranked_results[:3]:
            p_id = chunk['parent_id']
            if p_id not in seen_parent_ids:
                seen_parent_ids.add(p_id)
                parent_data = self.parent_collection.get(ids=[p_id])
                if parent_data and parent_data['documents']:
                    reconstructed_pubmed_texts.append(parent_data['documents'][0])
                    meta = parent_data['metadatas'][0]
                    citations_list.append(f"- PMID: {meta.get('pmid')} | Title: {meta.get('title')} | ({meta.get('year', '2026')})")

        full_pubmed_context = "\n\n--- NEXT PUBMED ARTICLE ---\n\n".join(reconstructed_pubmed_texts)
        citations_string = "\n".join(citations_list)
        graph_info = reranked_results[0].get('graph_context', "ไม่พบข้อเท็จจริงความสัมพันธ์ในระบบกราฟ")

        prompt = ChatPromptTemplate.from_template(
            "คุณเป็นระบบปัญญาประดิษฐ์ทางการแพทย์ จงวิเคราะห์และตอบคำถามอิงตามหลักฐานงานวิจัยที่ระบุ\n"
            "และระบุ Citations ในเนื้อหาที่นำมาใช้เสมอตามจริยธรรมแพทย์ ห้ามสร้างข้อเท็จจริงเอง\n\n"
            "--- บทความวิจัย PubMed ตัวเต็ม ---\n{pubmed_context}\n\n"
            "--- ข้อมูลความสัมพันธ์จากระบบกราฟ ---\n{graph_context}\n\n"
            "--- รายการอ้างอิง ---\n{citations}\n\n"
            "คำถาม: {query}\nคำตอบ:"
        )
        
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({
            "pubmed_context": full_pubmed_context,
            "graph_context": graph_info,
            "citations": citations_string,
            "query": query
        })
import os
import json
import re
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pubmed_fetcher import PubMedFetcher
from rag_system import PubMedMedicalRAGSystemV2

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

load_dotenv()

# -----------------------------------------------------------------
# 💡 เปลี่ยนมาใช้ Lifespan ในการเปิด-ปิดโมดูลแทน on_event (Modern FastAPI)
# -----------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: เปิดใช้งาน Resource
    global fetcher, pubmed_rag, llm_rewriter
    fetcher = PubMedFetcher()
    pubmed_rag = PubMedMedicalRAGSystemV2()
    llm_rewriter = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0, 
        api_key=os.getenv("GOOGLE_API_KEY")
    )
    yield
    # Shutdown: เคลียร์ Resource เมื่อปิดเซิร์ฟเวอร์
    pubmed_rag.close()
    print("🔌 Connections closed safely.")

app = FastAPI(title="PubMed Web-Based Live RAG API", version="2.0", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str
    max_articles: int = 5

def llm_clean_pubmed_query(user_query: str) -> str:
    """
    ใช้ Gemini สกัดเอาเฉพาะ Medical Keywords 
    *ปลด try-except ออกเพื่อให้โยน ChatGoogleGenerativeAIError ไปให้ API Handler ดักจับได้ถูกต้อง*
    """
    prompt = ChatPromptTemplate.from_template(
        "You are a medical research assistant. Extract 2-3 core English keywords (e.g., drug names, disease names, or symptoms) "
        "from the user's query to be used in PubMed search engine. "
        "Do not include verbs, questions, or stop words like 'and', 'or', 'mechanism'. "
        "Respond ONLY with the keywords separated by spaces.\n\n"
        "User Query: {query}\n"
        "PubMed Keywords:"
    )
    chain = prompt | llm_rewriter | StrOutputParser()
    return chain.invoke({"query": user_query}).strip()


@app.post("/api/ask")
async def ask_question(payload: QueryRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty")
        
    print(f"\n🕵️ User Query: {payload.query}")
    
    # -----------------------------------------------------------------
    # สเตปที่ 1: แปลงคำค้นหา (LLM Rewriter)
    # -----------------------------------------------------------------
    try:
        search_keyword = llm_clean_pubmed_query(payload.query)
        print(f"🎯 Optimized Search Keyword for PubMed: '{search_keyword}'")
    except ChatGoogleGenerativeAIError as e:
        return handle_gemini_error(e, "ขั้นตอนการแปลงคำค้นหา (Query Rewriter)")
    except Exception as e:
        # หาก LLM พังด้วยเหตุผลอื่นนอกเหนือจาก Quota ให้ Fallback ใช้คำดิบของผู้ใช้ค้นหาต่อแทนการพ่น 500
        print(f"⚠️ Rewriter failed due to generic error: {str(e)}. Fallback to raw query.")
        search_keyword = payload.query

    # -----------------------------------------------------------------
    # สเตปที่ 2: ดึงข้อมูลจาก PubMed API
    # -----------------------------------------------------------------
    print("🌐 Fetching data from PubMed API...")
    try:
        live_articles = fetcher.search_and_fetch(query=search_keyword, max_results=payload.max_articles)
    except Exception as e:
        print(f"❌ PubMed API Error: {str(e)}")
        live_articles = []
    
    # -----------------------------------------------------------------
    # สเตปที่ 3: กระบวนการนำเข้าข้อมูลสู่คลัง (Data Ingestion)
    # -----------------------------------------------------------------
    if not live_articles:
        print("⚠️ No live articles found from API. Reverting to local storage knowledge.")
    else:
        print(f"📡 Debug - Found PMIDs from PubMed: {[a['pmid'] for a in live_articles]}")
        print(f"📥 Ingesting {len(live_articles)} articles into Vector & Graph DB...")
        
        ingested_count = 0
        for article in live_articles:
            try:
                pubmed_rag.ingest_pubmed_article(
                    pmid=article["pmid"],
                    title=article["title"],
                    abstract=article["abstract"],
                    metadata=article["metadata"]
                )
                ingested_count += 1
            except ChatGoogleGenerativeAIError as e:
                return handle_gemini_error(
                    e, 
                    f"ขั้นตอนการนำเข้าข้อมูล (เซฟสำเร็จไปแล้ว {ingested_count}/{len(live_articles)} บทความ)"
                )
            except Exception as e:
                print(f"⚠️ Skipping article {article['pmid']} due to Ingestion Error: {str(e)}")
                continue

    # -----------------------------------------------------------------
    # สเตปที่ 4: ประมวลผลและสร้างคำตอบสรุป (Reranking & Generation)
    # -----------------------------------------------------------------
    print("🧠 Generating final synthesis response...")
    try:
        answer = pubmed_rag.generate_answer(
            query=payload.query, 
            filtered_metadata={"category": "Live Search"}
        )
        
        return {
            "status": "success",
            "optimized_keyword": search_keyword,
            "fetched_articles_count": len(live_articles),
            "answer": answer
        }
        
    except ChatGoogleGenerativeAIError as e:
        return handle_gemini_error(e, "ขั้นตอนการสร้างคำตอบสุดท้าย (Synthesis Generation)")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Generation Error: {str(e)}")


# =====================================================================
# 🛠️ HELPER FUNCTION สำหรับการสร้างชุดข้อมูล Error ของ Gemini
# =====================================================================
def handle_gemini_error(exc: ChatGoogleGenerativeAIError, step_info: str) -> JSONResponse:
    error_msg = str(exc)
    
    if "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
        match = re.search(r"retry in ([\d\.]+)\s*s", error_msg)
        # ceil (not int/truncate): rounding down would tell the client to retry
        # slightly BEFORE Google's quota has actually reset, risking another 429.
        wait_seconds = math.ceil(float(match.group(1))) if match else 60

        reset_dt_utc = datetime.now(timezone.utc) + timedelta(seconds=wait_seconds)
        # ISO 8601 with explicit UTC offset: unambiguous regardless of where the
        # server is deployed, and includes the date so a reset that crosses
        # midnight isn't misread as "already passed today".
        reset_at_iso = reset_dt_utc.isoformat()
        # Human-friendly local time for the Thai-language hint message.
        reset_at_local = reset_dt_utc.astimezone(ZoneInfo("Asia/Bangkok")).strftime("%H:%M:%S (%d %b)")

        return JSONResponse(
            status_code=429,  
            content={
                "status": "quota_exceeded",
                "failed_at": step_info,
                "message": "โควตาการใช้งาน Gemini API (Free Tier) สำหรับช่วงเวลานี้เต็มแล้ว",
                "suggested_retry_seconds": wait_seconds,
                "reset_at": reset_at_iso,
                "reset_at_local": reset_at_local,
                "hint": "กรุณารอตนระบบแจ้ง หรือผูกบัตรเครดิตใน Google AI Studio เพื่อเปลี่ยนเป็นแผน Pay-As-You-Go"
            }
        )
    
    return JSONResponse(
        status_code=502,
        content={
            "status": "llm_error",
            "failed_at": step_info,
            "message": f"เกิดข้อผิดพลาดในการประมวลผลจากโมเดลของ Gemini: {error_msg}"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
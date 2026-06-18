import os
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

class PubMedFetcher:
    def __init__(self):
        self.api_key = os.getenv("NCBI_API_KEY", "")
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    def search_and_fetch(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """ค้นหาและดึงข้อมูลบทความวิจัยจาก PubMed ล่าสุด พร้อมระบบ Bypass SSL และยืนยันตัวตนเบื้องต้น"""
        try:
            # 1. ค้นหาเพื่อเอารายการ PMID
            search_url = f"{self.base_url}esearch.fcgi"
            search_params = {
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": max_results,
                "tool": "MedicalRAGAppV2",           # ระบุชื่อแอปพลิเคชันให้ NCBI รับรู้
                "email": "student@tu.ac.th"          # อีเมลสมมติเพื่อป้องกันโดนบล็อก Request
            }
            if self.api_key:
                search_params["api_key"] = self.api_key

            #💡 เพิ่ม verify=False เพื่อป้องกันปัญหา SSL Certificate Error บน macOS
            search_res = requests.get(search_url, params=search_params, verify=False).json()
            id_list = search_res.get("esearchresult", {}).get("idlist", [])

            print(f"📡 Debug - Found PMIDs from PubMed: {id_list}") # ไลน์ไว้ช่วยตรวจสอบผลลัพธ์
            if not id_list:
                return []

            # 2. นำ PMID ไปดึงเนื้อหาตัวเต็ม (Abstract & Title)
            fetch_url = f"{self.base_url}efetch.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "xml"
            }
            if self.api_key:
                fetch_params["api_key"] = self.api_key

            fetch_res = requests.get(fetch_url, params=fetch_params, verify=False)
            return self._parse_pubmed_xml(fetch_res.text)
        except Exception as e:
            # 💡 พิมพ์บอก Error ออกมาตรงๆ บน Terminal ให้เห็นกันชัดๆ ว่าติดขัดที่สเตปไหน
            print(f"❌ Error fetching from PubMed API: {e}")
            return []

    def _parse_pubmed_xml(self, xml_data: str) -> List[Dict[str, Any]]:
        """แปลงข้อมูล XML จาก PubMed ให้อยู่ในรูป Dict สรุปเนื้อหา"""
        articles = []
        try:
            root = ET.fromstring(xml_data)
            for article in root.findall(".//PubmedArticle"):
                pmid = article.find(".//PMID").text
                
                title_node = article.find(".//ArticleTitle")
                title = "".join(title_node.itertext()).strip() if title_node is not None else "No Title"

                abstract_nodes = article.findall(".//AbstractText")
                abstract_text = " ".join(["".join(node.itertext()).strip() for node in abstract_nodes]) if abstract_nodes else "No Abstract"

                journal_node = article.find(".//Journal/Title")
                journal = journal_node.text if journal_node is not None else "Unknown Journal"

                year_node = article.find(".//JournalIssue/PubDate/Year")
                year = year_node.text if year_node is not None else "2026"

                articles.append({
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract_text,
                    "metadata": {
                        "journal": journal,
                        "year": year,
                        "category": "Live Search"
                    }
                })
        except Exception as parse_error:
            print(f"❌ XML Parsing Error: {parse_error}")
        return articles
import time
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from filereader import read_multiple_pdfs

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = InMemoryVectorStore(embeddings)

DOC_PATHS = [
    "pdfs/climate_change.pdf",
    "pdfs/global_warming.pdf"
]

docs = read_multiple_pdfs(DOC_PATHS)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

print(f"split documentation into {len(all_splits)} chunks")

BATCH_SIZE = 80
for i in range(0, len(all_splits), BATCH_SIZE):
    batch = all_splits[i : i + BATCH_SIZE]
    vector_store.add_documents(documents=batch)
    print(f"indexed {min(i + BATCH_SIZE, len(all_splits))}/{len(all_splits)} chunks")
    
    if i + BATCH_SIZE < len(all_splits):
        print("Menunggu 65 detik untuk reset kuota API...")
        time.sleep(65)

print("Selesai melakukan indexing semua dokumen!")
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

pdfs_dir = 'pdfs/'

def upload_pdf(file):
    with open(pdfs_dir+file.name, 'wb') as f:
        f.write(file.getbuffer())
        
def load_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    documents = loader.load()
    return documents

file_path='nistspecialpublication800-22r1a.pdf'
docuements = load_pdf(file_path)

def create_chunk(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0, add_start_index=True)
    chunks = text_splitter.split_documents(documents)
    return chunks

text_chunks = create_chunk(docuements)

ollama_model_name="deepseek-r1:1.5b"

def get_embeddings_model(ollama_model_name):
    embeddings = OllamaEmbeddings(model=ollama_model_name)
    return embeddings

FAISS_DB_PATH="vector_db/db_faiss"
faiss_db=FAISS.from_documents(text_chunks, get_embeddings_model(ollama_model_name))
faiss_db.save_local(FAISS_DB_PATH)                             

import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def build_retriever(
    pdf_dir: str = config.DEFAULT_PDF_DIR,
    FAISS_DIR: str = config.FAISS_DIR,
    rebuild: bool = False,
):
    if not rebuild and os.path.exists(FAISS_DIR):
        store = FAISS.load_local(
            FAISS_DIR, embeddings, allow_dangerous_deserialization=True
        )
        return store.as_retriever(search_kwargs={"k": config.TOP_K})

    loader = PyPDFDirectoryLoader(pdf_dir, glob="**/*.pdf", silent_errors=True)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    store = FAISS.from_documents(chunks, embeddings)
    os.makedirs(FAISS_DIR, exist_ok=True)
    store.save_local(FAISS_DIR)
    return store.as_retriever(search_kwargs={"k": config.TOP_K})
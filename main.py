import os
import json
from typing import List
from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

class RAGPipeline:
    def __init__(
        self,
        llm_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        storage_dir: str = "./storage",
        device_map: str = "auto",
        max_new_tokens: int = 256,
    ):
        """Initialize RAG pipeline components.
        
        Args:
            llm_model: Hugging Face model id or local path for generation.
            embedding_model: Sentence-Transformer model for embeddings.
            storage_dir: Directory for storing FAISS index and metadata.
            device_map: Device placement for the HF causal LM ("cpu", "cuda", "auto").
            max_new_tokens: Maximum number of tokens to generate per response.
        """
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.prompt_template = None
        self.num_context_docs = 3
        self.storage_dir = storage_dir
        self.index_path = os.path.join(storage_dir, "faiss_index")
        self.metadata_path = os.path.join(storage_dir, "metadata.json")
        self.supported_extensions = (".pdf", ".txt")
        self._hf_model = None
        self._hf_tokenizer = None
        self._current_temperature = None
        
        # Create storage directory if it doesn't exist
        os.makedirs(storage_dir, exist_ok=True)

    def _ensure_hf_components(self):
        """Lazy-load the Hugging Face tokenizer and model."""
        if self._hf_tokenizer is None:
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                self.llm_model,
                use_fast=True,
            )
            if self._hf_tokenizer.pad_token is None:
                self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token
        if self._hf_model is None:
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.llm_model,
                device_map=self.device_map,
            )

    def _build_llm(self, temperature: float) -> HuggingFacePipeline:
        """Create a LangChain LLM wrapper around a HF text-generation pipeline."""
        self._ensure_hf_components()
        text_pipeline = pipeline(
            "text-generation",
            model=self._hf_model,
            tokenizer=self._hf_tokenizer,
            max_new_tokens=self.max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=self._hf_tokenizer.pad_token_id,
        )
        self._current_temperature = temperature
        return HuggingFacePipeline(pipeline=text_pipeline)
        
    def load_document(self, file_path: str):
        """Load document from file path (supports PDF and TXT)."""
        lower_path = file_path.lower()
        if lower_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif lower_path.endswith('.txt'):
            loader = TextLoader(file_path)
        else:
            raise ValueError("Unsupported file format. Use PDF or TXT files.")
        
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s)")
        return documents

    def load_documents(self, path: str):
        """Load documents from a file or every supported file in a directory."""
        if os.path.isdir(path):
            all_documents: List[Document] = []
            for entry in sorted(os.listdir(path)):
                file_path = os.path.join(path, entry)
                if not os.path.isfile(file_path):
                    continue
                if not entry.lower().endswith(self.supported_extensions):
                    continue
                docs = self.load_document(file_path)
                all_documents.extend(docs)
            if not all_documents:
                raise ValueError(
                    f"No supported PDF/TXT files found in directory: {path}"
                )
            print(f"Total documents loaded from directory: {len(all_documents)}")
            return all_documents
        if os.path.isfile(path):
            return self.load_document(path)
        raise FileNotFoundError(f"Path does not exist: {path}")
    
    def chunk_documents(self, documents, chunk_size: int = 500, chunk_overlap: int = 100):
        """Split documents into smaller chunks."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks):
        """Create FAISS vector store from document chunks and save metadata."""
        # Create FAISS index
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            normalize_L2=True,
        )
        
        # Save FAISS index
        self.vectorstore.save_local(self.index_path)
        
        # Save metadata (document chunks) as key-value pairs
        metadata = {}
        for i, chunk in enumerate(chunks):
            metadata[str(i)] = {
                "page_content": chunk.page_content,
                "metadata": chunk.metadata
            }
        
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"FAISS vector store created with {len(chunks)} chunks")
        print(f"Index saved to: {self.index_path}")
        print(f"Metadata saved to: {self.metadata_path}")
        return self.vectorstore
    
    def setup_qa_chain(self, temperature: float = 0.0, num_context_docs: int = 3):
        """Set up the question-answering components (retriever + LLM)."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Run create_vectorstore first.")
        
        # Create custom prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""
        
        self.prompt_template = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Initialize Hugging Face LLM
        if self.llm is None or self._current_temperature != temperature:
            self.llm = self._build_llm(temperature)
        
        # Initialize retriever
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": num_context_docs}
        )
        self.num_context_docs = num_context_docs
        
        print(f"QA components set up successfully with {self.llm_model}")
    
    def query(self, question: str):
        """Query the RAG pipeline."""
        if not self.retriever or not self.llm or not self.prompt_template:
            raise ValueError("QA components not initialized. Run setup_qa_chain first.")
        
        # Retrieve documents via vectorstore to avoid compatibility issues with retriever wrappers
        source_documents = self.vectorstore.similarity_search(question, k=self.num_context_docs)
        context = "\n\n".join(doc.page_content for doc in source_documents)
        prompt = self.prompt_template.format(context=context, question=question)
        response = self.llm.invoke(prompt)
        if hasattr(response, "content"):
            answer = response.content
        elif isinstance(response, str):
            answer = response
        elif isinstance(response, dict) and "text" in response:
            answer = response["text"]
        else:
            answer = str(response)
        
        return {
            "answer": answer,
            "source_documents": source_documents
        }
    
    def build_pipeline(self, input_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Build complete RAG pipeline from a file or all supported files in a folder."""
        print(f"\n{'='*50}")
        print("Building RAG Pipeline")
        print(f"{'='*50}\n")
        
        # Step 1: Load document(s)
        documents = self.load_documents(input_path)
        
        # Step 2: Chunk documents
        chunks = self.chunk_documents(documents, chunk_size, chunk_overlap)
        
        # Step 3: Create vector store
        self.create_vectorstore(chunks)
        
        # Step 4: Setup QA chain
        self.setup_qa_chain()
        
        print(f"\n{'='*50}")
        print(f"Pipeline Ready!")
        print(f"{'='*50}\n")
    
    def load_from_disk(self):
        """Load existing FAISS index and metadata from disk."""
        if not os.path.exists(self.index_path) or not os.path.exists(self.metadata_path):
            raise ValueError("No saved index found. Build pipeline first.")
        
        # Load FAISS index
        self.vectorstore = FAISS.load_local(
            self.index_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Load metadata
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        print(f"Loaded FAISS index with {len(metadata)} chunks")
        print(f"Index loaded from: {self.index_path}")
        print(f"Metadata loaded from: {self.metadata_path}")
        
        # Setup QA chain
        self.setup_qa_chain()
        
def main():
    """Example usage of RAG pipeline."""
    
    # Initialize pipeline with a Hugging Face model
    rag = RAGPipeline(llm_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    
    # Option 1: Build new pipeline from a document or entire folder
    data_path = "./data"  # Change to your file or folder path
    rag.build_pipeline(data_path)
    
    # Option 2: Load existing pipeline from disk (uncomment to use)
    # rag = RAGPipeline(llm_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    # rag.load_from_disk()
    
    # Query the pipeline
    questions = [
        "What companies has the candidate Pallavi Arivukkarasu worked for?",
        "What companies has the candidate Devdutt Oruganti worked for?",
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        start_time = datetime.now()
        result = rag.query(question)
        end_time = datetime.now()
        print(f"Time taken: {end_time - start_time}")
        print(f"Answer: {result['answer']}")
        print(f"\nSources used:")
        for j in result['source_documents']:
            print(f"- {j.metadata}")
        print("-" * 50)


if __name__ == "__main__":
    main()

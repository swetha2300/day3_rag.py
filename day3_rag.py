# day3_rag.py
"""
Day 3: RAG System with Semantic Search
======================================

This script implements:
1. Vector database storage using OllamaEmbeddings (nomic-embed-text) and ChromaDB
2. Semantic retriever for top-k similarity search
3. RAG chain using ChatOllama (qwen2.5:1.5b)
4. Testing with multiple questions

Prerequisites:
- Ollama running locally (ollama serve)
- Models: ollama pull nomic-embed-text && ollama pull qwen2.5:1.5b
- Packages: pip install langchain-community langchain-core langchain-chroma
"""

import sys
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# =============================================================================
# Day 2 Chunks (REPLACE WITH YOUR ACTUAL DAY 2 CHUNKED DOCUMENTS)
# =============================================================================

DAY2_CHUNKS = [
    "Artificial Intelligence (AI) is a branch of computer science focused on creating systems capable of performing tasks that typically require human intelligence. These tasks include visual perception, speech recognition, decision-making, and language translation.",
    
    "Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.",
    
    "Deep Learning is a subset of machine learning based on artificial neural networks with multiple layers. It has been particularly successful in image recognition, natural language processing, and speech recognition tasks.",
    
    "Transformer architectures, introduced in the paper 'Attention is All You Need', have revolutionized natural language processing. They use self-attention mechanisms to process input sequences in parallel rather than sequentially.",
    
    "Large Language Models (LLMs) are deep learning models trained on massive text corpora to understand and generate human language. Examples include GPT-4, Claude, and open-source models like Llama and Qwen.",
    
    "Retrieval-Augmented Generation (RAG) combines retrieval systems with generative AI. Instead of relying solely on parametric knowledge stored in model weights, RAG retrieves relevant documents from an external knowledge base to ground the generation in factual information.",
    
    "Vector databases like ChromaDB store high-dimensional embeddings of text. They enable semantic search by finding vectors that are close together in embedding space, representing similar meanings rather than just keyword matches.",
    
    "Embeddings are dense vector representations of text that capture semantic meaning. Models like nomic-embed-text convert sentences into vectors where similar meanings are closer together in the vector space."
]

# =============================================================================
# Exercise 1: Store Chunks in a Vector Database
# =============================================================================

def exercise_1_store_chunks(chunks):
    """
    Exercise 1: Use OllamaEmbeddings with nomic-embed-text to generate embeddings 
    and store the chunks in a ChromaDB vector store.
    """
    print("\n" + "="*80)
    print("Exercise 1: Store Chunks in Vector Database")
    print("="*80)
    
    print(f"\nLoading {len(chunks)} chunks from Day 2...")
    
    # Initialize OllamaEmbeddings with nomic-embed-text
    print("Initializing OllamaEmbeddings (model: nomic-embed-text)...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Create ChromaDB vector store
    print("Creating ChromaDB vector store...")
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name="day3_rag_collection",
        persist_directory="./chroma_db_day3"  # Persist to disk for future use
    )
    
    print(f"✅ Successfully stored {len(chunks)} chunks in ChromaDB")
    return vectorstore

# =============================================================================
# Exercise 2: Build a Semantic Retriever
# =============================================================================

def exercise_2_build_retriever(vectorstore, k=3):
    """
    Exercise 2: Create a retriever from the ChromaDB vector store that returns 
    the top-k most semantically similar chunks for a given query.
    """
    print("\n" + "="*80)
    print("Exercise 2: Build Semantic Retriever")
    print("="*80)
    
    # Create retriever with top-k configuration
    print(f"\nConfiguring retriever (top_k={k})...")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    
    # Test with sample question as requested
    test_query = "How does deep learning relate to artificial intelligence?"
    print(f"\nTesting retriever with sample query: '{test_query}'")
    
    retrieved_docs = retriever.invoke(test_query)
    
    print(f"\n✅ Retrieved {len(retrieved_docs)} semantically similar chunks:")
    for i, doc in enumerate(retrieved_docs, 1):
        content = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
        print(f"\n  [{i}] {content}")
    
    return retriever

# =============================================================================
# Exercise 3: Build a RAG Chain
# =============================================================================

def exercise_3_build_rag_chain(retriever):
    """
    Exercise 3: Build a RAG chain that:
    - Takes a user question
    - Retrieves top chunks using semantic retriever
    - Stuffs them into a prompt template with {context} and {question}
    - Sends to ChatOllama (qwen2.5:1.5b) and returns generated answer
    """
    print("\n" + "="*80)
    print("Exercise 3: Build RAG Chain")
    print("="*80)
    
    # Initialize ChatOllama with qwen2.5:1.5b
    print("\nInitializing ChatOllama (model: qwen2.5:1.5b)...")
    llm = ChatOllama(model="qwen2.5:1.5b")
    
    # Create prompt template with context and question placeholders
    print("Creating prompt template...")
    template = """Answer the question based only on the following context. 
If the context doesn't contain relevant information, say you don't have enough information.

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)
    
    # Helper function to format retrieved documents into single string (Stuff method)
    def format_docs(docs):
        return "\n\n".join(f"Chunk {i+1}: {doc.page_content}" for i, doc in enumerate(docs))
    
    # Build the RAG chain using LCEL (LangChain Expression Language)
    print("Constructing RAG chain...")
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("✅ RAG chain built successfully")
    print("\nChain structure:")
    print("  Question → Retriever → Format Docs → Prompt → LLM → Output")
    
    return rag_chain

# =============================================================================
# Exercise 4: Test with Multiple Questions
# =============================================================================

def exercise_4_test_questions(rag_chain, retriever):
    """
    Exercise 4: Ask at least 3 different questions about the documents.
    For each, print the question, retrieved chunks, and generated answer.
    """
    print("\n" + "="*80)
    print("Exercise 4: Test with Multiple Questions")
    print("="*80)
    
    questions = [
        "What is the difference between AI, machine learning, and deep learning?",
        "How do transformer architectures work and why are they important?",
        "Explain Retrieval-Augmented Generation and its benefits.",
        "What role do vector databases play in semantic search?"
    ]
    
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'─'*80}")
        print(f"Test {i}/{len(questions)}")
        print(f"{'─'*80}")
        print(f"\n❓ Question: {question}\n")
        
        # Retrieve chunks for inspection (as requested)
        print("🔍 Retrieved Chunks:")
        retrieved_docs = retriever.invoke(question)
        
        for j, doc in enumerate(retrieved_docs, 1):
            content = doc.page_content
            display_content = content[:200] + "..." if len(content) > 200 else content
            print(f"\n   Chunk {j}: {display_content}")
        
        # Generate answer using RAG chain
        print(f"\n🤖 Generating answer...")
        answer = rag_chain.invoke(question)
        
        print(f"\n💡 Answer: {answer}\n")
        
        results.append({
            "question": question,
            "chunks": retrieved_docs,
            "answer": answer
        })
    
    return results

# =============================================================================
# Main Execution
# =============================================================================

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                    Day 3: RAG Implementation                          ║
    ║         Semantic Search + Retrieval-Augmented Generation             ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    print("Prerequisites:")
    print("  • Ollama must be running locally")
    print("  • Required models: nomic-embed-text, qwen2.5:1.5b")
    print("\nTo download models:")
    print("  ollama pull nomic-embed-text")
    print("  ollama pull qwen2.5:1.5b")
    print()
    
    try:
        # Exercise 1: Vector Store Setup
        vectorstore = exercise_1_store_chunks(DAY2_CHUNKS)
        
        # Exercise 2: Semantic Retriever
        retriever = exercise_2_build_retriever(vectorstore, k=3)
        
        # Exercise 3: RAG Chain
        rag_chain = exercise_3_build_rag_chain(retriever)
        
        # Exercise 4: Testing
        results = exercise_4_test_questions(rag_chain, retriever)
        
        # Final Summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"\n✅ Processed {len(DAY2_CHUNKS)} document chunks")
        print(f"✅ Built semantic retriever (top-3)")
        print(f"✅ Executed RAG pipeline with qwen2.5:1.5b")
        print(f"✅ Answered {len(results)} test questions")
        
        print("\n" + "="*80)
        print("KEY TAKEAWAY")
        print("="*80)
        print("""
Semantic search retrieves by MEANING, not keywords. 

This enables:
  • Finding relevant documents without exact keyword matches
  • Understanding synonyms and related concepts
  • Context-aware retrieval that captures semantic relationships
  
This is the core retrieval engine behind RAG systems, allowing LLMs to 
generate responses grounded in retrieved factual context rather than 
relying solely on parametric knowledge.
        """)
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("\nTroubleshooting:")
        print("1. Is Ollama running? Run: ollama serve")
        print("2. Check installed models: ollama list")
        print("3. Install packages: pip install langchain-community langlangchain-core langchain-chroma")
        sys.exit(1)

if __name__ == "__main__":
    main()

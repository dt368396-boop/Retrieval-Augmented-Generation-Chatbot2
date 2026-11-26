import os
import uuid
import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from pydantic import BaseModel, Field

SEMANTIC_K = 8
BM25_K = 8
FINAL_K = 5
RRF_CONSTANT = 60

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)
vectorstore = Chroma(collection_name="advanced_rag_collection",persist_directory="./chroma_db",embedding_function=embeddings)
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
#ingestion
bm25 = None
indexed_documents = []
# REBUILD BM25 INDEX
def rebuild_bm25():
    global bm25
    global indexed_documents
    stored = vectorstore.get()
    indexed_documents = []
    texts = stored.get("documents", [])
    metadatas = stored.get("metadatas", [])
    for text, metadata in zip(texts, metadatas):
        if text and text.strip():
            doc = Document(page_content=text,metadata=metadata or {})
            indexed_documents.append(doc)
    if indexed_documents:
        tokenized_corpus = [doc.page_content.lower().split() for doc in indexed_documents]
        bm25 = BM25Okapi(tokenized_corpus)
    else:
        bm25 = None
    print("BM25 index created")
    print("Total indexed chunks:", len(indexed_documents))

def index_pdfs(files):
    if not files:
        return "Please upload PDF files."
    documents = []
    for file_path in files:
        filename = os.path.basename(file_path)
        try:
            reader = PdfReader(file_path)
            for page_number, page in enumerate(reader.pages,start=1):
                text = page.extract_text() or ""
                if text.strip():
                    doc = Document(page_content=text,metadata={
                            "source": filename,
                            "page": page_number
                        }
                    )
                    documents.append(doc)
        except Exception as error:
            print(f"Error reading {filename}: {error}")
    if not documents:
        return "No readable text found in uploaded PDFs."

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    ids = [str(uuid.uuid4()) for i in chunks]
    vectorstore.add_documents(documents=chunks,ids=ids)
    # Rebuild BM25 after ingestion
    rebuild_bm25()
    filenames = sorted(set(doc.metadata["source"] for doc in documents))
    return (
        f"Successfully indexed {len(filenames)} PDF files.\n"
        f"Pages extracted: {len(documents)}\n"
        f"Chunks created: {len(chunks)}\n"
        f"Files: {', '.join(filenames)}"
    )
#end ingestion
#query handling and response back
rewrite_prompt = ChatPromptTemplate.from_template("""
You are a question reformulation assistant.

Rewrite the latest question as a standalone question.

Rules:
- Resolve references such as it, that and this.
- Use conversation history when needed.
- Preserve the original meaning.
- Do not answer the question.
- Do not introduce new information.

Conversation history:
{history}

Latest question:
{question}

Standalone question:
""")

def reformulate_question(question, history):
    if not history:
        return question
    history_text = "\n".join(f"{item['role']}: {item['content']}" for item in history[-6:]
        if isinstance(item.get("content"), str)
    )
    response = llm.invoke(rewrite_prompt.format_messages(history=history_text,question=question))
    return response.content.strip()

#QUERY EXPANSION
expansion_prompt = ChatPromptTemplate.from_template("""
Generate three alternative search queries for the question.

Use different wording but preserve the original meaning.

Return exactly three alternative queries.
One query per line.
Do not answer the question.

Question:
{question}
""")
def expand_query(question):
    response = llm.invoke(expansion_prompt.format_messages(question=question))

    alternatives = []

    # Get Gemini response
    content = response.content

    # Convert list response into text
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )

    # Split response into separate lines
    for line in str(content).splitlines():
        line = line.strip()

        # Remove simple numbering and bullet points
        line = line.lstrip("0123456789.-) ").strip()

        if line:
            alternatives.append(line)

    queries = [question] + alternatives[:3]

    # Remove duplicate queries
    return list(dict.fromkeys(queries))

# HYBRID SEARCH USING BM25 + CHROMA
def hybrid_search(queries):
    if bm25 is None:
        return []
    fused_scores = {}
    document_map = {}
    for query in queries:
        # A. Semantic search
        semantic_docs = vectorstore.similarity_search(query,k=SEMANTIC_K)
        semantic_ranking = []
        for doc in semantic_docs:
            # Use document metadata and content as identity
            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content
            )
            semantic_ranking.append(key)
            document_map[key] = doc
        # B. Keyword search using BM25
        query_tokens = query.lower().split()
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_indices = sorted(range(len(bm25_scores)),key=lambda i: bm25_scores[i],reverse=True)[:BM25_K]
        keyword_ranking = []
        for index in bm25_indices:
            doc = indexed_documents[index]
            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content
            )
            keyword_ranking.append(key)
            document_map[key] = doc
        # C. Reciprocal Rank Fusion
        for ranking in [semantic_ranking,keyword_ranking]:
            for position, key in enumerate(ranking,start=1):
                score = 1 / (RRF_CONSTANT + position)
                fused_scores[key] = (fused_scores.get(key, 0) + score)
    # Sort chunks using combined RRF scores
    ranked_candidates = sorted(fused_scores.items(),key=lambda item: item[1],reverse=True)
    candidates = [document_map[key] for key, score in ranked_candidates[:20]]
    return candidates

RERANK_THRESHOLD = 0.15

def rerank_documents(question, documents):
    if not documents:
        return []
    passages = []
    for index, doc in enumerate(documents):
        passages.append({"id": index,"text": doc.page_content,"meta": doc.metadata})
    request = RerankRequest(query=question,passages=passages)
    results = ranker.rerank(request)
    reranked_docs = []
    for result in results:
        doc = documents[int(result["id"])]
        score = float(result["score"])
        if score >= RERANK_THRESHOLD:
            reranked_docs.append((doc, score))
        if len(reranked_docs) == FINAL_K:
            break
    return reranked_docs

def retrieve_documents(question, history=None):
    # Step 1: Question reformulation
    standalone_question = reformulate_question(question,history or [])
    print(standalone_question)
    # Step 2: Query expansion
    queries = expand_query(standalone_question)
    print("\nExpanded queries:")
    for query in queries:
        print("-", query)
    # Step 3: Hybrid retrieval
    # caching
    candidates = hybrid_search(queries)
    print("Hybrid search results:", len(candidates))
    # print(candidates)
    #step 4 Reranking
    final_documents = rerank_documents(standalone_question, candidates)
    print("Final reranked results:", len(final_documents))
    return standalone_question, final_documents

answer_prompt = ChatPromptTemplate.from_template("""
You are a document-based question-answering assistant.

Answer the question using ONLY the retrieved context.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If the context does not contain the answer,
   say exactly:

   I could not find this information in the provided documents.

4. Cite sources using filename and page number.
5. Put citations next to relevant claims.

Context:
{context}

Question:
{question}

Answer:
""")

def generate_answer(question, docs):
    if not docs:
        return ("I could not find this information in the provided documents.")
    context_parts = []
    for doc, score in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        context_parts.append(
            f"""
            [Source: {source}, Page: {page}]

            {doc.page_content}
            """
        )
    context = "\n\n".join(context_parts)
    response = llm.invoke(answer_prompt.format_messages(context=context,question=question))
    answer = response.content
    # Attach exact source information
    sources = sorted(set((doc.metadata.get("source", "Unknown"),doc.metadata.get("page", "Unknown"))
                         for doc, score in docs))
    source_text = "\n".join(f"- {filename}, Page {page}" for filename, page in sources)
    return (f"{answer}\n\n"f"Retrieved sources:\n{source_text}")


def chatbot(question, history):
    # Step 1: Retrieve relevant documents
    standalone_question, docs = retrieve_documents(question,history)
    #step2 to generate answer
    answer = generate_answer(standalone_question, docs)
    return answer


def respond(message, history):
    answer = chatbot(message, history)
    updated_history = history + [{
        "role": "user",
        "content": message
    },
        {
            "role": "assistant",
            "content": answer
        }
    ]
    return updated_history, ""
#end
#evaluatiom
EVALUATION_DATASET = [
    {
        "question": "If a projectile breaks into two parts during its motion, why can the lighter part come to rest while the heavier part moves with increased horizontal velocity?",
        "relevant_pages": [
            ("concepts_of_physics_by_h.c._verma_volume_1.pdf", 161),
            ("concepts_of_physics_by_h.c._verma_volume_1.pdf", 148)
        ]
    },
    {
        "question": "If a projectile breaks into two parts and both fragments have zero vertical velocity immediately after the explosion, why do they undergo equal vertical displacements in the same time interval?",
        "relevant_pages": [
            ("concepts_of_physics_by_h.c._verma_volume_1.pdf", 161)
        ]
    },
    {
        "question": "Why can two fragments of an exploding projectile hit the ground at the same time even though their horizontal velocities are different?",
        "relevant_pages": [
            ("concepts_of_physics_by_h.c._verma_volume_1.pdf", 161)
        ]
    }
]
def evaluate_retrieval(test_cases, k=5):
    total_recall = 0
    total_reciprocal_rank = 0
    evaluated = 0
    for case in test_cases:
        question = case["question"]
        gold_pages = set(case["relevant_pages"])
        # Evaluate final reranked results
        standalone_question, docs = retrieve_documents(question,history=[])
        ranked_pages = [(doc.metadata.get("source", ""),doc.metadata.get("page", -1))
            for doc, score in docs[:k]]
        retrieved_pages = set(ranked_pages)
        if not gold_pages:
            continue
        hits = gold_pages.intersection(retrieved_pages)
        # Recall@K
        recall = len(hits) / len(gold_pages)
        # Mean Reciprocal Rank
        reciprocal_rank = 0
        for position, page in enumerate(ranked_pages,start=1):
            if page in gold_pages:
                reciprocal_rank = 1 / position
                break
        total_recall += recall
        total_reciprocal_rank += reciprocal_rank
        evaluated += 1
        print("\nQuestion:", question)
        print("Recall@K:", recall)
        print("Reciprocal Rank:", reciprocal_rank)

    if evaluated == 0:
        return "No valid evaluation cases found."
    average_recall = total_recall / evaluated
    mrr = total_reciprocal_rank / evaluated
    return (
        f"Retrieval Evaluation (K={k})\n\n"
        f"Test questions: {evaluated}\n"
        f"Recall@{k}: {average_recall:.3f}\n"
        f"MRR: {mrr:.3f}"
    )
# generation evaluation
class RAGQuality(BaseModel):
    faithfulness_score: float = Field(ge=0,le=1)
    answer_relevance_score: float = Field(ge=0,le=1)
    faithfulness_reason: str
    relevance_reason: str
judge_prompt = ChatPromptTemplate.from_template("""
Evaluate this RAG answer.

Question:
{question}

Retrieved context:
{context}

Generated answer:
{answer}

Evaluate two dimensions.

1. Faithfulness:
Is every factual claim in the answer supported
by the retrieved context?

2. Answer relevance:
Does the answer directly address the question?

Give each score between 0 and 1.

A refusal when context is insufficient should not
automatically receive perfect scores. Evaluate
the actual answer and its usefulness.

Provide concise explanations.
""")
judge = llm.with_structured_output(RAGQuality)
def evaluate_answer(question, answer, docs):
    context = "\n\n".join(doc.page_content for doc, score in docs)
    result = judge.invoke(judge_prompt.format_messages(question=question,answer=answer,
            context=context or "No relevant context retrieved."))
    return result
#end
def run_full_evaluation():
    # Retrieval evaluation
    retrieval_report = evaluate_retrieval(EVALUATION_DATASET,k=5)
    #generation evaluation
    faithfulness_scores = []
    relevance_scores = []
    for case in EVALUATION_DATASET:
        question = case["question"]
        standalone_question, docs = retrieve_documents(question, history=[])
        answer = generate_answer(standalone_question, docs)
        quality = evaluate_answer(standalone_question, answer, docs)
        faithfulness_scores.append(quality.faithfulness_score)
        relevance_scores.append(quality.answer_relevance_score)
        print("\nQuestion:", question)
        print("Answer:", answer)
        print("Faithfulness:", quality.faithfulness_score)
        print("Answer relevance:", quality.answer_relevance_score)

    if not faithfulness_scores:
        return (retrieval_report + "\nNo answer evaluations available.")
    avg_faithfulness = (sum(faithfulness_scores) / len(faithfulness_scores))
    avg_relevance = (sum(relevance_scores) / len(relevance_scores))
    return (
            retrieval_report +
            "\n\nAnswer Evaluation\n\n" +
            f"Faithfulness: {avg_faithfulness:.3f}\n" +
            f"Answer relevance: {avg_relevance:.3f}"
    )


#end
rebuild_bm25()
with gr.Blocks() as demo:
    gr.Markdown("# Advanced Conversational RAG Chatbot")
    gr.Markdown("Multi-PDF RAG with hybrid search,query expansion, reranking and evaluation.")
    # CHATBOT TAB
    with gr.Tab("Chatbot"):
        pdf_files = gr.Files(label="Upload Multiple PDFs",file_count="multiple",file_types=[".pdf"],
            type="filepath")
        index_button = gr.Button("Index Documents",variant="primary")
        indexing_status = gr.Textbox(label="Indexing Status",interactive=False)
        index_button.click(fn=index_pdfs,inputs=pdf_files,outputs=indexing_status)
        chatbot_ui = gr.Chatbot(height=450)
        user_input = gr.Textbox(label="Ask a Question",placeholder="Ask something about your PDFs...")
        send_button = gr.Button("Send")
        clear_button = gr.Button("Clear Conversation")
        send_button.click(fn=respond, inputs=[user_input, chatbot_ui], outputs=[chatbot_ui, user_input])
        user_input.submit(fn=respond, inputs=[user_input, chatbot_ui], outputs=[chatbot_ui, user_input])

    with gr.Tab("RAG Evaluation"):
        gr.Markdown(
            """
            ### Evaluate RAG performance
            Metrics:
            - Recall@5
            - MRR
            - Faithfulness
            - Answer Relevance
            """
        )
        evaluate_button = gr.Button("Run RAG Evaluation", variant="primary")
        evaluation_output = gr.Textbox(label="Evaluation Results", lines=12, interactive=False)
        evaluate_button.click(fn=run_full_evaluation, outputs=evaluation_output)

demo.launch()



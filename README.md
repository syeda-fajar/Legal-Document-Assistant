# Legal Assistant RAG API + Local Agent Lab
 
This project has two parts:
 
1. **RAG API (working):** A FastAPI service that answers questions about uploaded PDFs, with page citations. It uses ChromaDB for search and the Gemini API for embeddings and answers.
2. **Agent Lab (experiment, measured):** A tool-using agent that I wrote myself. It runs on a small local model (Llama 3.2 3B via Ollama) and uses parts of the RAG API as tools. I measured it against the fixed RAG pipeline on a hand-checked test set of 66 questions on 4 documents. The agent is **not yet part of the API**.
The goal of this project is to learn how LLM agents work, measure them honestly, and build them as a real backend feature step by step.
 
---
 
## Status
 
| Part | Status |
|---|---|
| `POST /upload/`, `POST /ask/` (Gemini) | Working |
| Local model and local embeddings (Ollama) | Working, used in Agent Lab |
| Test set and results | Done: 66 questions, 4 documents, graded by hand (see Results) |
| Agent loop with 4 tools and saved traces | Working. Ties with fixed RAG overall, better on calculation, worse when the answer is not in the document |
| Answer checking step (against made-up answers) | Planned (next step) |
| Planning, simple router, multi-agent roles | Planned |
| `POST /agent/ask/` in the API | Planned |
| Switch between Gemini and local model | Planned |
| More tests, Docker | Planned |
 
---
 
## Features (RAG API)
 
- **Dynamic Collection Isolation:** Uploads files and routes search queries into separate database collections at runtime.
- **Idempotent Storage Updates:** Deletes existing chunks of a file in a collection before indexing a new version, so there are no duplicates.
- **Stateful Multi-Turn Conversations:** Keeps per-session chat history with a sliding window for follow-up questions.
- **Automated Query Rewriting:** Uses the model to turn follow-up questions ("that violation") into standalone queries before search.
- **Multi-Page Span Citation Mapping:** Detects chunks that cross page boundaries and stores page ranges as strings (for example `"1-2"`), so citations are never cut.
- **Validation Layer:** Rejects non-PDF files and PDFs with no extractable text (scanned images without OCR).
- **HTTP Error Mapping:** Maps database states and API rate limits to `404`, `503` and `502`.
- **Persistent Logging:** Writes milestones and full tracebacks to the console and to `backend_errors.log`.
- **API Key Authentication:** `X-API-Key` header checked with `secrets.compare_digest`.
- **Router-Level Dependencies:** Security is enforced for a whole route group, so no route is left open by mistake.
---
 
## Agent Lab (experiment)
 
**Idea:** In the fixed RAG pipeline, my code decides every step (rewrite, search once, answer). In an agent, the model decides what to do next: search, read a page, calculate, or answer. My code checks every request and runs the tools. The model never runs anything itself.
 
**How it works:**
 
1. The model gets the question and a system prompt that lists the tools.
2. It replies with JSON: either a tool call or a final answer with sources.
3. My code validates the JSON and the arguments, runs the tool, and sends the result back to the model.
4. This repeats until the model answers or the step limit (5) is reached.
5. Every run is saved as one line in a traces file (question, each tool call, result, final answer).
**Tools**
 
| Tool | What it does |
|---|---|
| `search_docs(query)` | Searches the indexed documents and returns chunks with file and page |
| `get_page(source_file, page)` | Returns the full clean text of one page (from a page map made at indexing time) |
| `calculator(expression)` | Safe arithmetic with `ast` (numbers and `+ - * / ( )` only) |
| `date_add(start_date, days)` | Adds days to a `YYYY-MM-DD` date |
 
**Guards in code (agent v2):** JSON validation with one retry, step limit, blocking of repeated identical tool calls, argument checks (for example `days` must be a whole number), and cleaning of the `sources` field. Agent v1 is the first version, without most of these guards.
 
---
 
## Experiments and Results
 
### Step 2: one document (26 questions)
 
- Document: one 2-page legal notice template (`contract.pdf`).
- 26 questions used (7 in the text, 2 across two places, 5 not in the text, 12 calculation or date questions), checked by hand, one run each.
| | Fixed RAG | Agent v1 | Agent v2 |
|---|---|---|---|
| All 26 questions | 17 | 17 (+1 partly correct) | 15 |
| Calculation / date (12) | 4 | 12 | 10 |
| Document questions (14) | 13 | 5 | 5 |
| Not in the text (5) | 5 | 1 | 0 |
| Average steps | 1 search | 3.0 | 2.5 |
 
Agent v2 added prompt changes and code guards to fix problems found in v1. Several things changed at once, so I cannot say which change caused which result. Agent v2 was **not** run again on the larger test set below.
 
### Step 3: 66 questions on 4 documents
 
This step answers one question: are the Step 2 results real, or just noise from one small document?
 
**Setup**
 
- Model: `llama3.2:3b` via Ollama, temperature 0. Embeddings: `nomic-embed-text` (local). Top 3 chunks per search.
- Documents: 4 PDFs: `contract.pdf` (the 2-page template), `service_agreement.pdf`, `nda.pdf`, `lease.pdf`.
- Test set: `testset.csv` with 67 rows. 66 are used. 1 is skipped because it needs a document I did not add.
- Question types: 22 calculation or date, 23 in the text (21 in one place, 2 across two places), 12 not in the text, 9 that need two or three files.
- I graded every answer **by hand**. One run per question. Grades are saved in `grades.csv`.
- Compared: fixed RAG and agent v1.
**Results (correct answers out of the number in brackets)**
 
| Type | Fixed RAG | Agent v1 |
|---|---|---|
| Calculation / date (22) | 9 | 18 |
| In the text (23) | 19 | 17 |
| Not in the text (12) | 12 | 6 |
| Needs two or more files (9) | 0 | 0 |
| **All (66)** | **40** | **41** |
 
Speed: about 15 seconds per question for fixed RAG (17 minutes in total) and about 50 seconds for the agent (55 minutes in total).
 
| Document | Fixed RAG | Agent v1 |
|---|---|---|
| contract (26) | 17 | 19 |
| lease (14) | 13 | 10 |
| nda (7) | 2 | 5 |
| service agreement (10) | 8 | 7 |
| two or more files (9) | 0 | 0 |
 
**How I read these numbers:** with 66 questions, a gap of 1 to 3 questions is noise. I only call a gap real if it is about 7 questions or more. By this rule:
 
- Calculation (gap of 9) is a real difference.
- Not in the text (gap of 6) is probably real, but there are only 12 questions.
- In the text (gap of 2) and every per-document gap (3 or less) are noise.
**What I found**
 
- Overall the two systems are tied (41 and 40). The result does not come from one document: all per-document gaps are 3 or less.
- The agent is much better on calculation and dates. Part of the weak fixed RAG score comes from my prompt ("answer only from the text, else NOT FOUND"). 11 of the 13 calculation failures of fixed RAG are `NOT FOUND`. So this is not a test of the model's math.
- Fixed RAG is better when the answer is not in the document. The agent makes up answers. Example (question 14, "How many PKR in court charges has the client already paid?"): the search found no amount, but the agent called the calculator with `100000000` and answered "100,000,000". On `contract.pdf` the agent got only 1 of 5 of these questions. The template has placeholders like `PKR [amount]`, and the agent copies them. On the other three documents the agent got 5 of 7 and fixed RAG got 7 of 7.
- `date_add` only adds days. It cannot add years (question 49: "4 years" became 4 days). In question 57 ("30 days before") the agent sent +30 instead of -30.
- Agent runs that failed: 4 questions ended at the step limit and 2 ended with broken JSON.
- Questions that need two or more files: both systems got 0 of 9. For the agent the causes are the step limit, broken JSON, `NOT FOUND` and wrong answers.
- The first fixed RAG run was not fair for these questions: it retrieved only 3 chunks in total for two documents. I re-ran the 9 questions with 3 chunks from **each** file. Result: still 0 of 9 (one answer was half right). In most rows the needed pages were among the retrieved chunks, so retrieval is probably not the main cause. More likely causes are the strict prompt or the small model with a long mixed context. I did not test this. The agent was not re-run.
- My script's exact-match score is too strict: 27 (agent) and 29 (fixed RAG) out of 66, against 41 and 40 by hand. All numbers above are hand grades.
**Retrieval check (first run, fixed RAG):** the correct page was in the retrieved chunks for 55 of 66 questions. 6 of the 11 misses were two-file questions, which only got 3 chunks in total.
 
**Limits of this test:** 4 short documents, one of them a template with placeholders. 66 questions, one run each, graded by one person (me). Small numbers per type (7 to 23). Agent v2 not re-run. The fixed RAG prompt hurts its calculation score. No fine-tuning. These results do not say how other models or other documents behave.
 
**Related work**
 
- Shen et al., *Small LLMs Are Weak Tool Learners: A Multi-LLM Agent* (EMNLP 2024), also reports weak tool use in small models and uses separate planner, caller and summarizer roles. My experiment is much smaller and uses prompts only.
- Yao et al., *ReAct* (ICLR 2023), Section 3.3, failure analysis: most ReAct failures are reasoning errors, including repeating the same steps (47%), and search results that do not help (23%). The paper also reports fewer made-up facts than chain-of-thought. I see the same kind of loop problem (questions that end at the step limit). My small model still made up answers, but my test is not comparable to the paper (very different model and task).
---
 
## System Architecture
 
The app separates the transport layer (API routes) from the service layer (vector search and text extraction).
 
### RAG API flow
 
1. **Client request** with document, session or query parameters.
2. **FastAPI layer** validates file types and payloads and returns HTTP status codes.
3. **Service layer** resolves history, rewrites follow-up questions, chunks text, and queries ChromaDB.
4. **Gemini layer** (Google GenAI SDK) creates embeddings, rewrites queries and writes answers.
### Agent Lab flow
 
```text
question
   |
   v
 model (Llama 3.2 3B, Ollama)
   |  returns JSON: tool call or final answer
   v
 my code: validate -> run tool -> add result to the conversation
   |                 (search_docs, get_page, calculator, date_add)
   v
 repeat (max 5 steps) -> answer + sources -> trace saved
```
 
---
 
## Key Engineering Decisions
 
### 1. ChromaDB instead of PostgreSQL pgvector
ChromaDB is an embedded vector store. It needs no separate database server and gives collection management out of the box, which is good for a fast prototype. I did not need to set up schemas or index settings (`HNSW`/`IVFFlat`).
 
### 2. One collection per document set
Each document set gets its own ChromaDB collection instead of one big collection with metadata filters. A query in one collection cannot return text from another.
 
### 3. Delete-before-write indexing
Before indexing a PDF, the service deletes old records for that filename in the collection. Re-uploading the same file does not create duplicates.
 
### 4. Service layer raises normal Python exceptions
Service functions raise exceptions like `ValueError`. Only the route functions turn them into `HTTPException`. This keeps the RAG service independent from FastAPI.
 
### 5. API key check with `secrets.compare_digest()`
The check takes constant time, so the key cannot be guessed with timing attacks.
 
### 6. Page spans with interval overlap
A chunk can cross a page break. The chunker checks interval overlap (`pb["start"] < end and pb["end"] > start`) against every page and keeps all pages it touches.
 
### 7. Page ranges stored as strings
ChromaDB metadata accepts only scalar values, not lists. Page spans are stored as strings like `"1"` or `"1-2"`.
 
### 8. Session memory and standalone query rewriting
Each session has its own sliding window (`ConversationMemory`). Follow-up questions are rewritten into standalone queries, and search uses only the rewritten query.
 
### 9. Agent experiments run on a small local model
I use a 3B model through Ollama. It runs on my own laptop (8 GB RAM, no paid API), I can repeat tests as often as I want, and a small model makes the failures easy to see. The result is not a statement about larger models.
 
### 10. Agent loop written by hand, no framework
I wrote the loop myself so that I understand what a framework would hide: JSON parsing, validation, step limits and traces.
 
### 11. One collection per embedding model
Vectors from different embedding models cannot be mixed. The local experiments use their own collections with `nomic-embed-text`, separate from the Gemini collections.
 
### 12. Page map for `get_page`
The chunks overlap and some are marked `"1-2"`, so joining chunks gives repeated text. At indexing time I save the clean text of each page in `pages_store.json` (file name -> page -> text). `get_page` reads from this map.
 
### 13. Grade by hand, report counts, save grades in a file
The script score was too strict, so I grade every answer by hand and save the grades once in `grades.csv`. I report counts (for example 41/66) and treat gaps under about 7 questions as noise.
 
### 14. Two-file questions search each file separately
For questions that need several files, fixed RAG takes the top 3 chunks from each file's collection and puts all chunks in one prompt. Searching once with 3 chunks in total was not fair to these questions.
 
---
 
## Known Limitations
 
- **No user accounts:** one shared `X-API-Key`. Anyone with the key can reach every collection.
- **No OCR:** scanned PDFs have no text, so they are rejected.
- **Single-node storage:** ChromaDB runs embedded with files on local disk. It cannot scale across several servers.
- **Memory is in RAM:** session history is lost when the server restarts.
- **Agent makes up answers** when the document has none (6 of 12 such questions in the 66-question test). No answer-checking step exists yet.
- **Agent fails on multi-file questions** (0 of 9), and so does fixed RAG with the current strict prompt.
- **Small test set:** 4 short documents, 66 questions, one run each, graded by one person. Only 9 multi-file questions. Agent v2 not re-run on the larger set.
- **Fixed RAG prompt blocks calculation,** so the calculation gap between the two systems is partly a prompt effect.
- **Agent is not in the API yet.** The model switch (Gemini or local) is also not done.
---
 
## Technology Stack
 
- **API:** FastAPI (ASGI)
- **Vector database:** ChromaDB (local files)
- **RAG API models:** Google GenAI SDK (`gemini-embedding-2`, `gemini-2.5-flash`)
- **Agent Lab models:** Ollama with `llama3.2:3b` and `nomic-embed-text`
- **Environment:** Anaconda / Python virtual environments
---
 
## Project Structure
 
```text
AiProject/
├── main.py                # FastAPI routes, payload schemas, HTTP error handling
├── try_chunks.py          # Test script for chunk boundaries and multi-page spans
├── test.py                # Unit tests for session memory and isolation
├── backend_errors.log     # Error tracebacks (auto-generated)
├── requirements.txt       # Dependencies
├── services/
│   ├── __init__.py
│   ├── memory.py          # Session memory and query rewriter
│   ├── pdf_processor.py   # Text extraction, chunking, page overlap mapping
│   ├── vector_store.py    # ChromaDB collections and embedding pipeline
│   └── search_engine.py   # Retrieval and question answering
└── agentLab/              # Agent experiments (does not change the API)
    ├── llm.py                   # chat() and embed() for local Ollama models
    ├── index_local.py           # Indexes a PDF with local embeddings and builds the page map
    ├── tools.py                 # search_docs, get_page, calculator, date_add
    ├── tool_loop.py             # First tool-calling loop (calculator, date)
    ├── run_agent.py             # Agent loop with 4 tools, step limit and guards
    ├── run_tests.py             # Fixed RAG baseline on the test set
    ├── testset.csv              # 67 test questions with expected answers (66 used)
    ├── results_rag.csv          # Fixed RAG results (66 questions)
    ├── results_agent_v1.csv     # Agent v1 results (66 questions)
    ├── two_files_rag_rerun.csv  # Fixed RAG re-run on 9 multi-file questions (3 chunks per file)
    ├── grades.csv               # Hand grades for both systems
    ├── traces.jsonl             # Saved agent runs (Step 2)
    ├── traces_v1.jsonl          # Saved agent v1 runs (66 questions)
    └── pages_store.json         # Clean text per page (made at indexing)
```
 
---
 
## Installation and Setup
 
### 1. Activate the environment
 
```bash
conda activate your_env
```
 
### 2. Gemini key (for the RAG API)
 
```DOS
set GEMINI_API_KEY=your_actual_api_key_here
```
 
```PowerShell
$env:GEMINI_API_KEY="your_actual_api_key_here"
```
 
### 3. Local models (for Agent Lab)
 
Install Ollama, then download the models while you have internet:
 
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```
 
---
 
## API Endpoints
 
### 1. Upload and index a document
 
- **Endpoint:** `POST /upload/`
- **Security:** `X-API-Key` header
- **Query parameter:** `collection_name`
- **Payload:** `multipart/form-data` with one PDF
Responses: `401` (bad key), `415` (not a PDF), `400` (no extractable text), `500` (embedding or database error).
 
### 2. Ask a question (multi-turn RAG)
 
- **Endpoint:** `POST /ask/`
- **Security:** `X-API-Key` header
```json
{
  "question": "What are the penalties specified for that violation?",
  "collection_name": "corporate_contracts_2026",
  "filename": "employment_agreement.pdf",
  "session_id": "dispute_session_1"
}
```
 
Responses: `401` (bad key), `404` (collection not found), `503` (Gemini free-tier quota used up). When the answer is not in the document, the API returns `found: false` or an empty sources list, so it does not give false citations and does not add the failed answer to the session memory.
 
### 3. Agent question (planned, not implemented yet)
 
`POST /agent/ask/` will run the agent loop and return the answer, the sources, the number of steps and a trace id. It will use the same `X-API-Key` check and the same error handling.
 
---
 
## Local Development and Testing
 
Chunking and multi-page tests:
 
```bash
python try_chunks.py
```
 
Memory and session tests:
 
```bash
python -m unittest test.py
```
 
Agent Lab (Ollama must be running):
 
```bash
cd agentLab
python index_local.py     # index the PDFs with local embeddings
python run_tests.py       # fixed RAG baseline on the test set
python run_agent.py       # agent run, writes the traces file
```
 
Start the API:
 
```bash
uvicorn main:app --reload
```
 
Open the interactive docs at `http://127.0.0.1:8000/docs`.
 
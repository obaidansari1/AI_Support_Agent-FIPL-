# AI ERP Support Ticket Assistant

An AI-powered support ticket assistant that analyses ERP-related complaints, retrieves relevant historical solutions, and helps determine the appropriate course of action.

The project uses a Hybrid Retrieval-Augmented Generation (RAG) approach that combines keyword-based retrieval with semantic search. It also implements confidence scoring, technical routing, role-based access control, and an offline fallback mechanism.

## Features

- Automatic support ticket analysis
- AI solvability detection
- Identification of incomplete or unclear tickets
- ERP module classification
- Hybrid keyword and semantic retrieval
- Evidence-based solution generation
- Technical team routing
- Role-based access control
- Prompt injection protection
- Evidence-based confidence scoring
- API cost and latency tracking
- Offline fallback when the LLM API is unavailable
- Automated evaluation and testing

## Architecture

```mermaid
flowchart TD
    A[Incoming Support Ticket] --> B[Ticket Analysis]
    B --> C[BM25 Keyword Search]
    B --> D[MiniLM Semantic Search]
    C --> E[Weighted RRF and Contextual Ranking]
    D --> E
    E --> F[Relevant Knowledge Sources]
    F --> G[LLM Solution Generation]
    G --> H{Valid API Response?}
    H -->|Yes| I[Grounded Solution]
    H -->|No| J[Offline Fallback]
    I --> K[Validation and Confidence Scoring]
    J --> K
    K --> L[Prediction JSON]
    L --> M[Role-Based Access Control]
    M --> N[Normal Solution]
    M --> O[Assigned Developer Technical Solution]
```

The diagram represents the main components of the system and the overall processing flow.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| BM25 | Keyword-based information retrieval |
| Sentence Transformers | Semantic text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Cosine Similarity | Vector similarity calculation |
| Weighted RRF | Combining retrieval rankings |
| Groq GPT-OSS 20B | Grounded solution generation |
| JSON and JSONL | Data storage and prediction output |
| Pytest | Automated testing |
| uv | Python dependency management |

## How the System Works

### 1. Ticket Analysis

The system analyses the incoming ticket to determine whether it represents a standard ERP support issue.

It also identifies unclear descriptions, missing information and the relevant ERP module.

### 2. Knowledge Retrieval

The knowledge base consists of:

- 60 historical support tickets
- 5 ERP module documents

BM25 retrieves documents using keyword matches, while MiniLM generates embeddings to retrieve documents based on semantic similarity.

Weighted Reciprocal Rank Fusion combines both rankings. Exact error-code matches, configuration keys and contextual relevance are also considered when ranking sources.

### 3. Solution Generation

Relevant historical tickets and module notes are provided to the LLM as context.

This helps generate solutions based on available evidence rather than relying entirely on the model's general knowledge.

Generated responses are validated before being accepted.

### 4. Offline Fallback

If the LLM API becomes unavailable, returns an invalid response or exceeds its timeout, the application falls back to deterministic processing using the retrieved knowledge.

This allows the application to continue operating without an external LLM connection.

### 5. Confidence Scoring

Confidence scores are calculated using available evidence, retrieval relevance and ticket information.

The system avoids presenting unsupported solutions as reliable answers when sufficient evidence is unavailable.

### 6. Role-Based Access Control

Technical solutions are restricted according to the viewer's role and developer assignment.

Access control is enforced using Python application logic rather than relying exclusively on LLM instructions.

## Supported ERP Modules

- Finance
- Inventory
- Sales
- Procurement
- HR and Payroll
- Other

## Project Structure

```text
FIPL-Winter-Assessment26-27/
|
|-- data/
|   |-- modules/
|   |-- tickets/
|   |-- schema/
|   |-- README.md
|
|-- solution/
|   |-- __init__.py
|   |-- __main__.py
|   |-- config.py
|   |-- retrieval.py
|   |-- pipeline.py
|   |-- llm.py
|   |-- security.py
|   |-- evaluation.py
|   |-- Other implementation modules
|
|-- tests/
|-- index/
|-- docs/
|-- examples/
|-- validation/
|-- submission_templates/
|
|-- submission/
|   |-- report.md
|   |-- metrics.json
|
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- uv.lock
|-- README.md
```

The `index/` directory contains locally generated retrieval data and cached embedding models.

## Installation and Setup

### Prerequisites

- Python 3.10 or newer
- uv package manager
- Git
- Internet connection for initial model download and optional LLM access

A dedicated GPU is not required. The embedding model can run on a CPU.

### 1. Clone the Repository

Clone this repository and open the project directory in your terminal.

```bash
git clone <YOUR_REPOSITORY_URL>
cd FIPL-Winter-Assessment26-27
```

### 2. Install Dependencies

```bash
uv sync
```

On Windows, if certificate configuration causes dependency installation issues, try:

```powershell
uv sync --native-tls
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Alternatively, commands can be executed using `uv run`.

### 4. Configure Environment Variables

Create a local `.env` file using the provided `.env.example`.

Windows:

```powershell
Copy-Item .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

To enable Groq-based solution generation, configure the following variables:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
LLM_TIMEOUT=8
```

A Groq API key can be obtained from:

https://console.groq.com/keys

Configure the model's input and output token pricing according to the selected provider and the variables documented in `.env.example`.

Gemini is also available as an alternative provider.

The application supports offline fallback when an API key is unavailable or an API request fails.

Do not commit the `.env` file or actual API keys to Git.

### 5. Download the Embedding Model

```bash
python -m solution cache-model
```

This downloads and caches the MiniLM embedding model locally.

### 6. Build the Knowledge Base Index

```bash
python -m solution index --tickets data/tickets/past_tickets.json
```

The index includes historical support tickets and ERP module documentation.

### 7. Verify Retrieval Status

```bash
python -m solution retrieval-status
```

When the semantic encoder is successfully loaded, the diagnostic should indicate that BM25 and semantic retrieval are available.

## Usage

The application provides four main command-line operations: indexing, prediction, evaluation and role-based viewing.

### 1. Indexing

```bash
python -m solution index --tickets data/tickets/past_tickets.json
```

This prepares the knowledge base for retrieval.

### 2. Ticket Prediction

Create a file named `my_tickets.jsonl`.

Each line should contain one ticket object.

Example:

```json
{"ticket_id":"T-90001","created_at":"2026-12-19T10:00:00Z","client_id":"C-001","priority":"P2","module":"inventory","subject":"Stock valuation failed","description":"The stock valuation job has been stuck for six hours and shows INV-VAL-900.","attachments_text":null}
```

Run:

```bash
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
```

The application generates one prediction for each input ticket.

### Prediction Output

The generated prediction includes:

- Ticket ID
- AI solvability decision
- Clarity assessment
- ERP module classification
- Technical routing decision
- Normal solution
- Restricted technical solution, when applicable
- Source citations
- Confidence score
- Processing latency
- Token usage
- API cost

The output follows the prediction schema provided in the assignment.

### 3. Evaluation

Run the evaluation using the company-provided practice dataset:

```bash
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

This generates the mandatory evaluation metrics.

The practice dataset is used exclusively for evaluation and is not included in the retrieval knowledge base.

### 4. Role-Based Viewing

View a ticket as a client:

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
```

View a ticket as a support employee:

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role support
```

View a ticket as a functional employee:

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role functional
```

View a ticket as the assigned developer:

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

View a ticket as an unassigned developer:

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_18 --assigned-to dev_17
```

## Access Control

| Role | Normal Solution | Technical Solution |
|---|---|---|
| Client | Yes | No |
| Support | Yes | No |
| Functional | Yes | No |
| Assigned Developer | Yes | Yes |
| Unassigned Developer | Yes | No |

Ticket descriptions are treated as untrusted input.

Instructions written inside a ticket cannot change the viewer's role or developer assignment.

The CLI demonstrates role-based access control. A production deployment would additionally require authentication, verified role assignments and restricted access to stored prediction files.

## Evaluation Metrics

The application calculates the following metrics:

| Metric | Description |
|---|---|
| Solvability Accuracy | Accuracy of AI versus manual routing decisions |
| Clarity F1 | F1 score for identifying unclear tickets |
| Technical Routing F1 | F1 score for identifying tickets requiring developers |
| Citation Hit Rate | Proportion of eligible tickets citing at least one expected source |
| Average API Cost | Average calculated API cost per processed ticket |

Additional evaluation diagnostics include module classification accuracy and P95 processing latency.

The latest official evaluation results are available in:

[submission/metrics.json](submission/metrics.json)

Results may vary depending on the configured retrieval mode, model availability and API response behaviour.

## Testing

Run the automated tests:

```bash
python -m pytest -q
```

The tests cover functionality such as:

- Retrieval
- Prediction validation
- Access control
- Prompt injection protection
- LLM response validation
- Offline fallback
- Evaluation metric calculations

## Submission Validation

After completing the required submission files, run:

```bash
python validation/validate_submission.py --submission submission/
```

To validate prediction records as well:

```bash
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

## Security Considerations

- API keys are stored in environment variables.
- Incoming ticket descriptions are treated as untrusted data.
- Technical solutions are restricted through application-level access control.
- Generated citations are validated against available knowledge sources.
- Invalid or failed LLM responses trigger fallback processing.
- Prediction files containing restricted technical information should not be shared publicly.

## Limitations

- The knowledge base contains a limited number of historical support tickets.
- Similar ticket descriptions may have different underlying causes.
- Conflicting contextual information and error codes may affect classification and routing.
- Online LLM generation depends on API availability and rate limits.
- Confidence scores are heuristic estimates rather than calibrated probabilities.
- The current implementation is a CLI application rather than a production support portal.

## Author

Obaid Ansari

Developed as part of the FIPL Winter Internship Assessment 2026–27.
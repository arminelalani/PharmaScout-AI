
# PharmaScout AI

### Evidence-Grounded and Feasibility-Aware Agentic AI for Drug Discovery and Development

**Author:** Armineh Rezagholilalani  
**Institution:** University of California, San Francisco (UCSF)  
**Program:** AI and Computational Methods in Drug Discovery and Development  
**Version:** V5  
**December 2026**

---

## 1. Project Overview

PharmaScout AI is an agentic research planning system designed to transform biomedical literature into evidence-grounded, resource-aware, and scientifically justified research proposals.

Unlike conventional LLM-based research assistants, PharmaScout evaluates not only the scientific rationale of a proposed project but also whether the required datasets can be identified and whether the research direction is compatible with the user's available resources, budget, and timeline.

The system integrates adaptive literature retrieval, structured evidence extraction, scientific verification, dataset discovery, feasibility assessment, and iterative proposal refinement.

## 2. Research Gap and Motivation

Drug discovery and development require substantial effort in identifying research gaps, reviewing scientific literature, evaluating existing methods, locating suitable datasets, and designing feasible research projects.

Although large language models can accelerate research ideation, their recommendations may contain:

- Unsupported scientific claims
- Incomplete literature coverage
- Unverified assumptions about dataset availability
- Unrealistic methodological recommendations
- Inadequate consideration of resource constraints

Traditional retrieval-augmented generation (RAG) improves access to scientific literature but does not necessarily determine whether a proposed research project can realistically be conducted.

PharmaScout addresses this gap by integrating scientific evidence retrieval with explicit dataset suitability assessment and feasibility-aware research planning.

Potential applications include:

- Drug safety and pharmacovigilance
- Drug repurposing research
- Computational pharmacology
- Biomarker discovery
- Translational research
- AI-driven pharmaceutical research planning

## 3. System Architecture

```mermaid
flowchart TD
    A[Research Question and Constraints] --> B[Adaptive Literature Retrieval]

    P[(PubMed MCP Server)] <--> B

    B --> C[Relevance Screening]
    C --> D[Concurrent Evidence Extraction]
    D --> E[Evidence Verification]

    E --> F[Scientist]
    F --> G[Critic]

    G --> H{Additional Evidence Needed?}
    H -->|Yes| I[Reflection and Targeted Retrieval]
    I --> G

    H -->|No or Limit Reached| J[Dataset Discovery]

    Z[(Zenodo MCP Server)] <--> J

    J --> K[Dataset Suitability Assessment]
    K --> L[Feasibility Assessment]
    L --> M[Deterministic Feasibility Gate]
    M --> N[Research Planner]

    N --> O[Proposal Validation]
    O --> Q{Revision Required?}

    Q -->|Yes, Within Limit| R[Proposal Revision]
    R --> O

    Q -->|No or Limit Reached| S[Final Research Report]

    T[(SQLite Checkpoints)] -.-> D
    T -.-> N

    U[Metrics and Token Tracking] -.-> S

    classDef input fill:#475569,color:white
    classDef literature fill:#2563eb,color:white
    classDef dataset fill:#0f766e,color:white
    classDef decision fill:#b45309,color:white
    classDef output fill:#475569,color:white

    class A input
    class B,C,D,E,F,G,I literature
    class J,K,L dataset
    class H,M,Q decision
    class S output
```

The workflow is implemented using LangGraph, with adaptive tool-calling agents built using LangChain.

## 4. Technical Implementation

### 4.1 Adaptive Literature Retrieval

The literature retrieval component uses a ReAct-style agent connected to a custom PubMed MCP server.

The agent can:

- Generate biomedical search queries
- Execute searches through the PubMed API
- Inspect retrieved publications
- Reformulate unsuccessful or overly restrictive queries
- Remove duplicate publications using PMID identifiers
- Record search metadata and retrieval history

Bounded search iterations prevent unrestricted retrieval loops.

### 4.2 Structured Scientific Evidence Extraction

Retrieved publications are screened according to their relevance to the research question.

Publications are classified as:

- Direct
- Indirect
- Background
- Irrelevant

For included publications, the system extracts 17 structured evidence fields:

1. Objective
2. Study design
3. Population
4. Dataset
5. Sample size
6. Prediction unit
7. Prediction target
8. Index event
9. Prediction horizon
10. Data modality
11. Inputs
12. Method
13. Results
14. Performance metrics
15. Validation design
16. Limitations
17. Data availability

Pydantic schemas enforce structured model outputs.

### 4.3 Sentence-Based Evidence Verification

To reduce unsupported scientific interpretations, abstracts are divided into numbered sentences.

Instead of generating supporting quotations directly, the model references sentence identifiers associated with extracted claims.

The system reconstructs supporting quotations from the original abstract and performs additional semantic verification.

Evidence is assigned one of four statuses:

- Reported
- Not reported
- Not applicable
- Unclear

A bounded correction mechanism attempts to recover missing or unsupported evidence fields.

Missing information in an abstract is not treated as proof that the information is absent from the full publication.

### 4.4 Scientist, Critic, and Reflection

The Scientist component synthesizes extracted evidence to identify research gaps and generate candidate research ideas.

The Critic evaluates whether additional scientific evidence is needed.

When appropriate, a bounded reflection loop performs targeted literature retrieval before updating the research assessment.

This allows the system to revise its initial understanding rather than relying exclusively on a single retrieval step.

### 4.5 Dataset Discovery Using MCP

A separate tool-calling agent searches Zenodo through a custom dataset MCP server.

Dataset metadata may include:

- Dataset title and description
- Persistent identifiers
- Access restrictions
- License information
- File metadata
- Publication date

A shared query cache reduces redundant dataset retrieval across candidate research ideas.

### 4.6 Dataset Suitability Assessment

Candidate datasets are evaluated against research-specific requirements, including:

- Prediction unit
- Outcome compatibility
- Required features
- Temporal compatibility
- Sample size, when reported
- Access restrictions

Dataset candidates are classified as promising, conditional, unsuitable, or insufficiently documented.

Deterministic validation rules complement LLM-based assessments.

Dataset suitability is assessed at the metadata level; actual dataset contents are not automatically validated.

### 4.7 Feasibility-Aware Research Planning

The feasibility component incorporates:

- Available datasets
- Required data modalities
- Research budget
- Project duration
- Computational resources
- User-defined access restrictions

A deterministic feasibility gate prevents unsupported claims of execution readiness.

When suitable data cannot be identified, the planner may propose a conditional research direction or an alternative literature-based study.

### 4.8 Proposal Validation and Revision

The final research proposal includes:

- Research question
- Specific aims
- Methodology
- Evaluation strategy
- Data requirements
- Scientific claims and citations
- Risks and assumptions
- Timeline
- Budget
- Limitations

The validator checks structured scientific claims, estimated costs, and timeline constraints.

When validation issues are detected, a bounded revision loop attempts to improve the proposal.

### 4.9 Reliability and Checkpointing

The system implements persistent SQLite-based checkpointing at two levels:

- LangGraph workflow checkpoints
- Individual publication-processing checkpoints

Interrupted workflows can resume without repeating successfully completed stages or previously saved publication processing.

Persistent metrics track recorded model usage across execution attempts.

### 4.10 Performance Optimization

Several optimization techniques are implemented:

- Sentence identifier-based evidence extraction
- Deduplication of repeated supporting quotations
- Compact evidence representations using quotation banks
- Shared dataset-search caching
- Controlled asynchronous publication processing
- Bounded search and revision loops

Publication processing supports up to three concurrent tasks.

## 5. Comparative Evaluation

PharmaScout supports three execution modes:

| Feature | LLM-only | RAG | Agentic |
|---|---|---|---|
| Research proposal generation | Yes | Yes | Yes |
| Literature retrieval | No | Yes | Yes |
| Adaptive retrieval | No | No | Yes |
| Structured evidence extraction | No | No | Yes |
| Evidence verification | No | No | Yes |
| Dataset discovery | No | No | Yes |
| Feasibility gate | No | No | Yes |
| Iterative proposal revision | No | No | Yes |

### Case Study: MRONJ Risk Prediction

The three architectures were evaluated using the following research question:

> Machine learning prediction of medication-related osteonecrosis of the jaw after tooth extraction.

Research constraints:

- Budget: USD 500
- Timeline: 12 weeks
- Computational resources: Laptop
- Data access: Public datasets only
- No confirmed access to clinical records or radiographs

All three modes used GPT-4.1-mini.

### End-to-End Results

| Metric | LLM-only | RAG | Agentic |
|---|---:|---:|---:|
| Runtime (seconds) | 19.67 | 37.01 | 388.67 |
| Recorded LLM calls | 2 | 5 | 106 |
| Input tokens | 1,326 | 12,321 | 237,441 |
| Output tokens | 1,170 | 1,756 | 36,610 |
| Total tokens | 2,496 | 14,077 | 274,051 |
| Retrieved publications | 0 | 5 | 24 |
| Publications with structured evidence | 0 | 0 | 23 |
| Extracted evidence fields | 0 | 0 | 391 |
| Dataset search calls | 0 | 0 | 8 |
| Recorded failed LLM calls | 0 | 0 | 0 |

### Qualitative Findings

Both baseline architectures proposed predictive modeling studies that depended on unverified assumptions about public data availability.

The agentic architecture performed explicit dataset discovery and suitability assessment.

When no suitable dataset was identified within the search scope, the system flagged the original predictive modeling direction as blocked by data requirements and proposed an alternative systematic review and potential meta-analysis.

This illustrates the potential value of feasibility-aware research planning, although the additional reasoning and verification stages increase computational cost.

These results represent an exploratory single-case comparison, not evidence of general superiority across biomedical research tasks.

## 6. Performance Benchmarks

Evidence-processing optimizations were evaluated using the same three publications.

| Implementation | Runtime (s) | Total tokens |
|---|---:|---:|
| Original extraction | 255.69 | 33,028 |
| Sentence-based extraction | 66.38 | 19,352 |
| Context optimization | 69.49 | 15,774 |
| Controlled concurrency | 27.54 | 15,690 |

Relative to the original extraction experiment:

- Runtime decreased by approximately 89.2%.
- Total token consumption decreased by approximately 52.5%.

Controlled concurrency reduced runtime from 69.49 seconds to 27.54 seconds in the final comparison.

These measurements are based on individual experimental runs. API latency, model output variability, and provider-side caching may influence the results.

The measurements apply to the evidence-processing component rather than the entire workflow.

## 7. Repository Structure

```text
PharmaScout-AI/
├── pharmascout.py
├── pubmed_server.py
├── dataset_server.py
├── dataset_agent.py
├── checkpoint_store.py
├── metrics_store.py
├── profile.json
├── requirements.txt
├── .env.example
├── .gitignore
├── test_*.py
├── reports_v5/
└── README.md
```

| File | Purpose |
|---|---|
| pharmascout.py | Main workflow and agent orchestration |
| pubmed_server.py | PubMed MCP server |
| dataset_server.py | Zenodo MCP server |
| dataset_agent.py | Dataset discovery and suitability assessment |
| checkpoint_store.py | Persistent publication checkpoints |
| metrics_store.py | Persistent performance metrics |
| profile.json | Example research configuration |
| test_*.py | Component and integration tests |
| reports_v5/ | Example end-to-end research reports |

## 8. Installation

The project was developed and tested using Python 3.14 on macOS.

Clone this repository and open its root directory.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a local environment configuration:

```bash
cp .env.example .env
```

Add your own OpenAI API key to the `.env` file.

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4.1-mini
```

NCBI credentials can optionally be configured.

An internet connection is required for external API calls. OpenAI API usage may incur charges.

## 9. Research Configuration

Edit `profile.json` to define your research question and available resources.

```json
{
  "topic": "Machine learning prediction of medication-related osteonecrosis of the jaw after tooth extraction",
  "budget_usd": 500,
  "time_weeks": 12,
  "resources": "Laptop; public datasets only; no confirmed access to clinical records or radiographs"
}
```

The research budget describes the proposed research project, not an API spending limit.

## 10. Running PharmaScout

### Agentic mode

```bash
python pharmascout.py --profile profile.json --mode agentic --output reports
```

### Standard RAG mode

```bash
python pharmascout.py --profile profile.json --mode rag --output reports
```

### LLM-only baseline

```bash
python pharmascout.py --profile profile.json --mode llm --output reports
```

### Run all three modes

```bash
python pharmascout.py --profile profile.json --mode all --output reports
```

### Persistent execution

```bash
python pharmascout.py --profile profile.json --mode agentic --output reports --thread-id experiment-001
```

Resume an interrupted execution:

```bash
python pharmascout.py --profile profile.json --mode agentic --output reports --thread-id experiment-001 --resume
```

Use a new thread identifier for a new independent experiment.

## 11. Testing

The repository includes tests for:

- Sentence-based evidence reconstruction
- Context compression
- Dataset caching
- Feasibility assessment
- Proposal revision
- Controlled concurrency
- Persistent checkpoints
- Workflow recovery
- Metrics persistence

Examples of local tests that do not require paid LLM calls:

```bash
python test_concurrency.py
python test_context_optimization.py
python test_checkpoint.py
python test_paper_checkpoint.py
python test_paper_recovery.py
python test_workflow_recovery.py
python test_metrics_store.py
python test_metrics_callback.py
python test_runtime_store.py
python test_run_recovery.py
```

Some additional experimental scripts require external APIs or intermediate development reports that are not included in the public repository.

## 12. Limitations

- Literature retrieval primarily relies on PubMed abstracts rather than full-text publications.
- Retrieval is bounded and is not equivalent to an exhaustive systematic review.
- Dataset discovery currently focuses on Zenodo.
- Dataset assessments rely on metadata rather than direct inspection of underlying data.
- LLM-based scientific verification can accept incomplete or incorrect interpretations.
- A feasible dataset candidate does not establish actual execution readiness.
- Comparative evaluation currently covers one research case.
- Model responses and execution times may vary across repeated runs.
- API usage is recorded, but a strict global token or monetary spending cap is not implemented.
- Generated research proposals require independent expert review.

PharmaScout is an educational research prototype and is not intended for clinical diagnosis, treatment recommendations, or autonomous scientific decision-making.

## 13. Technology Stack

- Python
- OpenAI GPT-4.1-mini
- LangChain
- LangGraph
- Model Context Protocol (MCP)
- Pydantic
- SQLite
- Asyncio
- PubMed / NCBI E-utilities
- Zenodo REST API

## 14. Academic Context

Developed as an open-ended AI final project at the University of California, San Francisco, within the AI and Computational Methods in Drug Discovery and Development program.

The project demonstrates the integration of agentic AI, biomedical information retrieval, scientific evidence verification, resource-aware research planning, and reliable AI software engineering.


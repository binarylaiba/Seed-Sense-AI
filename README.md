# 🌱 SeedSense AI

**Intelligent Seed Quality Inspection Agent**

*Smarter seed inspection. AI-powered insights. Human-guided decisions.*

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![CrewAI](https://img.shields.io/badge/Agents-CrewAI-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20%7C%20GPT--OSS%20120B-purple)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

SeedSense AI is an agentic system for inspecting canola seed X-ray images. It combines a computer vision inspection workflow, specialized AI agents, LLM-generated reports, and human-in-the-loop verification to make seed quality inspection more organized, efficient, and explainable.

Built for the **Agent Stack 48 Hackathon** by **NativelyAI Labs** (Track: Specialized AI Agents).

---

## Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution Overview](#-solution-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Multi-Agent Design](#-multi-agent-design)
- [Inspection Workflow](#-inspection-workflow)
- [Damage Categories](#-damage-categories)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Development Status](#-development-status)
- [Roadmap](#-roadmap)
- [Team](#-team)
- [License](#-license)

---

## 🌾 Problem Statement

Seed quality inspection is essential for agricultural productivity, but examining seeds for internal damage is slow and demanding. Typical challenges include:

- Manual examination of seed samples.
- Repetitive inspection of large image batches.
- Inconsistent organization of inspection results.
- Time-consuming report preparation.

SeedSense AI addresses this workflow by providing a central place to upload images, run inspections, flag uncertain results for review, and generate structured reports.

---

## 💡 Solution Overview

SeedSense AI provides an end-to-end workflow for canola seed X-ray inspection:

1. **Upload** single or batch X-ray images through the web interface.
2. **Validate and prepare** the inputs in the backend.
3. **Inspect** each image through a specialized inspection agent.
4. **Review** uncertain or unclassified results through a human-in-the-loop step.
5. **Summarize** the batch and generate a structured Markdown report with an LLM-powered reporting agent.
6. **Browse** results and inspection history in the frontend.

### Design Principles

- **No unsupported predictions.** Images without a validated classification are flagged for human review rather than assigned a label.
- **LLMs for language, not vision.** The language model writes reports; image classification is the job of a dedicated computer vision model.
- **Modular by design.** UI, API, orchestration, and agents are separated so each layer can evolve independently.
- **Traceable results.** Inspection outputs and reports are stored for later review.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Single Image Upload | Inspect an individual canola seed X-ray image. |
| Batch Image Upload | Process multiple seed images in one run. |
| Damage Classification | Designed around four damage categories: ND, LD, MD, HD. |
| Agent Orchestration | Specialized CrewAI agents handle inspection and reporting. |
| Automated Reporting | Generates structured Markdown inspection reports. |
| Human Review | Flags unclassified or uncertain results for verification. |
| Batch Analytics | Summarizes batch statistics and damage distribution. |
| Inspection History | Keeps organized records of past inspections. |

---

## 🏗️ System Architecture

SeedSense AI follows a layered, modular architecture that separates the user interface, API backend, image processing, agent orchestration, LLM integration, and reporting.

### High-Level Architecture

```mermaid
flowchart TD
    U([👤 User]) --> UI[Frontend Interface]

    subgraph Client
        UI
    end

    UI -->|HTTP / REST| API[FastAPI Backend]

    subgraph Backend
        API --> UP[Upload & Validation]
        UP --> IB[Inspection Bridge<br/>agent_bridge.py]
    end

    subgraph Agentic Layer · CrewAI
        IB --> IA[Seed Inspection Agent]
        IA --> IR[Inspection Result]
        IR --> HR{Needs Human<br/>Review?}
        HR -->|Yes| HV[Human Verification]
        HR -->|No| SUM[Batch Summary]
        HV --> SUM
        SUM --> RA[Seed Quality Report Agent]
    end

    subgraph LLM Provider
        RA --> G[Groq API<br/>GPT-OSS 120B]
    end

    G --> RP[Markdown Inspection Report]
    RP --> DB[(Inspection History<br/>& Results)]
    DB --> API
    API --> UI
```

### Component Breakdown

#### 1. Frontend Layer

The user-facing interface for interacting with the system.

**Responsibilities**
- Upload individual images and image batches.
- Display inspection results and damage distribution.
- Access generated reports and inspection history.

**Communicates with** the FastAPI backend over HTTP.

#### 2. Backend Layer (FastAPI)

The API gateway and workflow controller.

**Responsibilities**
- Expose REST endpoints for uploads, inspections, reports, and history.
- Validate incoming files (type, size, and integrity).
- Coordinate inspection workflows.
- Return results and reports to the frontend.

**Key module:** `backend/main.py`

#### 3. Image Processing Layer

Prepares images before they reach the agents.

**Responsibilities**
- Receive and validate X-ray images using Pillow.
- Normalize inputs and generate inspection metadata.
- Pass prepared inputs to the inspection bridge.

#### 4. Inspection Bridge

The integration boundary between the backend and the agent module.

**Responsibilities**
- Expose a stable interface to the backend (`run_inspection()`).
- Isolate the backend from agent internals so either side can change independently.

**Key module:** `backend/agent_bridge.py`

#### 5. Agentic AI Layer (CrewAI)

Specialized agents organized as a CrewAI crew.

| Agent | Role | Responsibility |
|---|---|---|
| Seed Inspection Agent | Seed Inspection Analyst | Runs the inspection step, works with available evidence, and avoids unsupported classifications. |
| Seed Quality Report Agent | Seed Quality Report Analyst | Analyzes batch summaries and produces structured Markdown reports without inventing missing values. |

**Key modules:** `agents/inspection_agent.py`, `agents/report_agent.py`

#### 6. LLM Integration Layer (Groq)

Provides language model access to the report agent.

- **Provider:** Groq
- **Model:** GPT-OSS 120B
- **Integration:** Through CrewAI using LiteLLM

The LLM is used for summarization and report writing only.

#### 7. Human-in-the-Loop Layer

Keeps people in control of final decisions.

- Unclassified or low-confidence results are routed to human review.
- Reviewers verify results before a batch summary is finalized.
- Verified outcomes flow into the same reporting pipeline.

#### 8. Reporting & History Layer

- Builds batch-level summaries from inspection results.
- Generates Markdown reports via the report agent.
- Stores results and reports to maintain inspection traceability.

---

## 🤖 Multi-Agent Design

### Agent Workflow

```mermaid
sequenceDiagram
    autonumber
    participant F as Frontend
    participant B as FastAPI Backend
    participant I as Inspection Agent
    participant H as Human Reviewer
    participant R as Report Agent
    participant G as Groq (GPT-OSS 120B)

    F->>B: Upload image(s)
    B->>B: Validate & prepare inputs
    B->>I: run_inspection(image)
    I-->>B: Inspection result

    alt Unclassified / uncertain
        B->>H: Flag for review
        H-->>B: Verified result
    end

    B->>B: Build batch summary
    B->>R: generate_report(summary)
    R->>G: Prompt with summary data
    G-->>R: Generated text
    R-->>B: Markdown report
    B-->>F: Results + report
```

### Agent Responsibilities

**Seed Inspection Agent**
- Supports the inspection workflow.
- Works only with available inspection evidence.
- Returns structured results, including an unclassified status when no validated model output exists.

**Seed Quality Report Agent**
- Consumes batch summaries provided by the backend.
- Presents damage distribution clearly.
- Highlights cases that require human review.
- Never fabricates missing inspection values.

---

## 🔬 Inspection Workflow

The end-to-end flow for a batch upload:

1. **Upload:** The user submits one or more X-ray images.
2. **Validate:** The backend checks file type, size, and readability.
3. **Inspect:** Each image is passed to `run_inspection()` via the bridge.
4. **Route:** Results needing review are flagged; the rest proceed directly.
5. **Verify:** Human reviewers confirm or correct flagged results.
6. **Summarize:** Results are aggregated into batch statistics.
7. **Report:** The report agent generates a structured Markdown report.
8. **Store & Display:** Results and reports are saved and shown in the UI.

---

## 🧬 Damage Categories

| Code | Category | Description |
|---|---|---|
| **ND** | No Damage | No detected internal damage |
| **LD** | Low Damage | Low level of internal damage |
| **MD** | Medium Damage | Moderate level of internal damage |
| **HD** | High Damage | High level of internal damage |

> **Note:** Reliable ND / LD / MD / HD labels depend on integrating and validating a trained computer vision model. Until then, all images are returned as *unclassified* and flagged for human review.

---

## ⚙️ Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.13 |
| Agent Framework | CrewAI (with LiteLLM) |
| LLM Provider | Groq |
| Language Model | GPT-OSS 120B |
| Backend | FastAPI |
| ASGI Server | Uvicorn |
| Image Processing | Pillow |
| Configuration | python-dotenv |
| Environment | Python venv |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```text
Seed-Sense-AI/
├── agents/
│   ├── __init__.py
│   ├── inspection_agent.py     # Seed Inspection Agent
│   └── report_agent.py         # Seed Quality Report Agent
│
├── backend/
│   ├── main.py                 # FastAPI app and routes
│   └── agent_bridge.py         # Backend ↔ agents integration
│
├── frontend/                   # User interface
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

> The structure reflects the intended organization and may be adjusted as the repository evolves.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.13**
- Git
- A **Groq API key** ([get one here](https://console.groq.com/))

### 1. Clone the Repository

```bash
git clone https://github.com/binarylaiba/Seed-Sense-AI.git
cd Seed-Sense-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install "crewai[litellm]"
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

> ⚠️ Never commit your `.env` file or expose your API key. Use `.env.example` as a template.

### 5. Run the Application

Backend and frontend run instructions will be added once integration and end-to-end testing are complete.

---

## 📊 Development Status

| Component | Status |
|---|---|
| Project Structure | ✅ Implemented |
| Python Environment | ✅ Configured |
| CrewAI Setup | ✅ Configured |
| Groq API Configuration | ✅ Configured |
| Inspection Agent Foundation | ✅ Implemented |
| Report Agent |  ✅ Implemented, integration testing completed|
| Human Review Placeholder | ✅ Implemented |
| Computer Vision Model |   ✅ Implemented|
| Frontend Integration |  ✅ Implemented |
| Backend Integration |  ✅ Implemented |
| End-to-End Testing |  ✅ Implemented |

### Current Behavior

The current `run_inspection()` function does **not** perform X-ray image classification. It returns an *unclassified* result and flags the image for human review. A validated computer vision model must be integrated before the system can reliably assign ND, LD, MD, or HD labels.

---

## 🔮 Roadmap

- [ ] Integrate a trained computer vision model for seed damage detection.
- [ ] Evaluate classification performance with appropriate metrics.
- [ ] Introduce confidence-based uncertainty handling.
- [ ] Improve explainability of inspection results.
- [ ] Expand support to additional seed varieties.
- [ ] Enhance batch analytics and reporting.
- [ ] Improve inspection history and traceability.

---

## 👩‍💻 Team

SeedSense AI is developed collaboratively across several areas:

- AI and Machine Learning
- Computer Vision
- Agentic AI and LLM Integration
- Backend Development
- Frontend Development
- System Integration and Testing

**Agentic AI & System Integration** responsibilities include the CrewAI environment setup, Groq-powered LLM integration, the inspection and report agent foundations, the `run_inspection()` and `generate_report()` interfaces, and support for human-in-the-loop workflows.

---

## 🏆 Hackathon

- **Event:** Agent Stack 48
- **Organizer:** NativelyAI Labs
- **Track:** Specialized AI Agents
- **Project:** SeedSense AI – Intelligent Seed Quality Inspection Agent

---

## 📄 License

License information will be added by the project maintainers.

---

<p align="center">
  <b>SeedSense AI</b><br/>
  Building smarter, more transparent, and human-guided agricultural inspection workflows.
</p>

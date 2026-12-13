# 🌱 SeedSense AI
### Intelligent Seed Quality Inspection Agent

**Smarter Seed Inspection. AI-Powered Insights. Human-Guided Decisions.**

SeedSense AI is an AI-powered seed quality inspection system designed to assist in analyzing canola seed X-ray images through intelligent inspection workflows, agentic AI, and human-in-the-loop verification.

The project aims to combine computer vision, multi-agent orchestration, and automated reporting to make seed quality inspection more organized, efficient, and explainable.

---

## 🌾 1. Problem Statement

Seed quality inspection is an important part of agricultural productivity. However, examining seeds for internal damage can be time-consuming and requires careful analysis.

Traditional inspection processes may involve:
- Manual examination of seed samples.
- Repetitive image inspection.
- Difficulty managing large batches of images.
- Time-consuming report preparation.
- Limited consistency in organizing inspection results.

SeedSense AI aims to improve this workflow by introducing an intelligent system that assists with image inspection, result organization, reporting, and human verification.

## 💡 2. Our Solution

SeedSense AI provides a centralized workflow for seed quality inspection.

Users can upload individual or multiple canola seed X-ray images, process inspection inputs, review available results, and generate structured reports.

The system combines:
- Image inspection workflow.
- Specialized AI agents.
- LLM-powered report generation.
- Human-in-the-loop verification.
- Batch-level inspection summaries.

## ✨ 3. Key Features

| Feature | Description |
|---|---|
| Single Image Upload | Upload an individual seed X-ray image. |
| Batch Image Upload | Process multiple seed images. |
| Damage Classification | Designed for four damage categories. |
| AI Agent Integration | Coordinate specialized tasks through CrewAI. |
| Automated Reporting | Generate structured inspection reports. |
| Human Review | Flag unclassified or uncertain results. |
| Inspection Analytics | Summarize batch statistics and damage distribution. |
| Inspection History | Maintain organized inspection records. |

## 🏗️ 4. System Architecture

SeedSense AI follows a modular architecture that separates the user interface, backend processing, agent orchestration, and inspection reporting.

### High-Level Architecture

```mermaid
flowchart TD
    U[User] --> UI[Frontend Interface]

    UI --> API[FastAPI Backend]

    API --> UP[Image Upload and Validation]
    UP --> IB[Inspection Bridge]

    IB --> IA[Inspection Agent]
    IA --> IR[Inspection Result]

    IR --> HR{Human Review Required?}
    HR -->|Yes| HV[Human Verification]
    HR -->|No| SM[Inspection Summary]
    HV --> SM

    SM --> RA[Report Agent]
    RA --> G[Groq API / GPT-OSS 120B]
    G --> RP[Generated Inspection Report]

    RP --> DB[Inspection History / Results]
    DB --> UI
```

### Architecture Components

**1. Frontend Layer**

The frontend provides the interface through which users interact with SeedSense AI.

Responsibilities:
- Upload individual images.
- Upload image batches.
- View inspection results.
- Review damage distribution.
- Access generated reports and inspection history.

**2. Backend Layer – FastAPI**

The backend manages communication between the frontend and AI components.

Responsibilities:
- Handle API requests.
- Validate uploaded files.
- Manage inspection workflows.
- Communicate with the agent module.
- Return inspection results and reports.

**3. Image Processing Layer**

This layer prepares uploaded images for inspection.

Responsibilities:
- Receive X-ray images.
- Validate image inputs.
- Prepare image paths and inspection data.
- Pass inspection inputs to the relevant component.

**4. Agentic AI Layer – CrewAI**

The agentic AI layer organizes specialized AI tasks.

It currently includes:

- Seed Inspection Agent.
- Seed Quality Report Agent.

These agents support the inspection and reporting workflow using the available evidence and inspection summaries.

**5. LLM Integration Layer – Groq**

Groq provides language model access for AI-powered tasks.

The project is configured to use GPT-OSS 120B for report generation through CrewAI.

**6. Human-in-the-Loop Layer**

Human verification is an important part of the system.

Unclassified or uncertain inspection results are flagged for human review instead of receiving unsupported classifications.

**7. Reporting and History Layer**

The reporting component generates structured Markdown reports using inspection summaries.

The system is designed to maintain inspection records and present batch-level statistics.

---

## 🤖 5. Multi-Agent Architecture

SeedSense AI uses the CrewAI framework to organize specialized AI agents.

### Agent 1 – Seed Inspection Agent

**Role:** Seed Inspection Analyst

Responsibilities:
- Support the inspection workflow.
- Work with available inspection evidence.
- Provide inspection-related information.
- Avoid unsupported image classifications.

### Agent 2 – Seed Quality Report Agent

**Role:** Seed Quality Report Analyst

Responsibilities:
- Analyze supplied batch summaries.
- Generate structured Markdown reports.
- Present damage distribution.
- Highlight cases requiring human review.
- Avoid inventing missing inspection values.

### Human-in-the-Loop Component

Responsibilities:
- Receive unclassified results.
- Review uncertain inspection cases.
- Support verification before finalizing results.

### Agent Workflow

```mermaid
flowchart TD
    A[Inspection Data] --> B[Inspection Agent]
    B --> C[Inspection Result]
    C --> D{Needs Review?}
    D -->|Yes| E[Human Review]
    D -->|No| F[Batch Summary]
    E --> F
    F --> G[Report Agent]
    G --> H[Groq LLM]
    H --> I[Markdown Inspection Report]
```

## 🔬 6. Seed Damage Categories

The inspection workflow is designed around four damage categories:

| Code | Category | Description |
|---|---|---|
| ND | No Damage | No detected internal damage |
| LD | Low Damage | Low level of damage |
| MD | Medium Damage | Moderate level of damage |
| HD | High Damage | High level of damage |

Classification results depend on the integration and validation of a suitable computer vision model.

## ⚙️ 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agentic AI Framework | CrewAI |
| LLM Provider | Groq |
| Language Model | GPT-OSS 120B |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Image Processing | Pillow |
| Environment Management | Python venv |
| Configuration | Python Dotenv |
| Version Control | Git and GitHub |

## 📁 8. Project Structure

```text
Seed-Sense-AI/
│
├── agents/
│   ├── __init__.py
│   ├── inspection_agent.py
│   └── report_agent.py
│
├── backend/
│   ├── main.py
│   └── agent_bridge.py
│
├── frontend/
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: The structure represents the intended organization. Adjust filenames and folders to match the final repository.*

## 🚀 9. Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Groq API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/binarylaiba/Seed-Sense-AI.git
cd Seed-Sense-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
pip install "crewai[litellm]"
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your `.env` file or expose your API key.

### Step 5: Run the Application

Backend and frontend startup instructions will be added after complete integration and testing.

---

## 📊 10. Development Status

| Component | Status |
|---|---|
| Project Structure | Implemented |
| Python Environment | Configured |
| CrewAI Setup | Configured |
| Groq API Configuration | Configured |
| Inspection Agent Foundation | Implemented |
| Report Agent | Implemented, integration testing pending |
| Human Review Placeholder | Implemented |
| Computer Vision Model | Pending |
| Frontend Integration | In Progress |
| Backend Integration | In Progress |
| End-to-End Testing | Pending |

### Current Implementation Note

The current inspection function does not perform actual X-ray image classification. It returns an unclassified result and flags the image for human review.

A validated computer vision model must be integrated before the system can reliably assign ND, LD, MD, or HD labels.

The LLM is used for language-based reporting, not as a substitute for a trained image classification model.

## 🔮 11. Future Scope

- Integrate a trained computer vision model for seed damage detection.
- Evaluate classification performance using appropriate metrics.
- Introduce confidence-based uncertainty handling.
- Improve explainability of inspection results.
- Expand support for additional seed varieties.
- Enhance batch analytics and reporting.
- Improve inspection history and traceability.

## 👩‍💻 12. Team Contributions

SeedSense AI is being developed collaboratively for the **Agent Stack 48 Hackathon by NativelyAI Labs**.

The project involves multiple development areas, including:
- AI and Machine Learning.
- Computer Vision.
- Agentic AI and LLM Integration.
- Backend Development.
- Frontend Development.
- System Integration and Testing.

### Agentic AI & System Integration Contribution

The Agentic AI module focuses on:
- Setting up the CrewAI environment.
- Configuring Groq-powered LLM integration.
- Developing the inspection and reporting agent foundations.
- Implementing the `run_inspection()` interface.
- Implementing the `generate_report()` interface.
- Preparing the agent module for backend integration.
- Supporting human-in-the-loop inspection workflows.

## 🏆 13. Hackathon Information

**Event:** Agent Stack 48

**Organizer:** NativelyAI Labs

**Track:** Specialized AI Agents

**Project:** SeedSense AI – Intelligent Seed Quality Inspection Agent

## 📄 License

License information will be added by the project maintainers.

---

<p align="center">
  <b>SeedSense AI</b><br/>
  Building smarter, more transparent, and human-guided agricultural inspection workflows.
</p>

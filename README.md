# 🌟 Personal Finance Advisor & AI Evaluator

A simple, smart AI tool that provides friendly personal finance advice and automatically evaluates the quality of its own answers using an AI Judge framework.

---

## 🏆 Evaluation Framework & Evaluation Process

> **Core Highlight**: This project uses **DeepEval** as the evaluation framework and **NVIDIA Nemotron-3 (30B)** as the AI Judge to rate and grade financial advice across 6 essential quality criteria.

### How the Evaluation Process Works:
1. **Financial Advice Generation**: The system asks the AI Financial Advisor a beginner question (e.g., *"How should I start investing with a small salary?"*).
2. **AI Judge Inspection**: The response is automatically passed to the AI Judge.
3. **Multi-Criteria Scoring**: The AI Judge grades the response on a **1 to 5 scale** across:
   - **Accuracy**: Is the financial advice factually correct?
   - **Clarity**: Is it easy for a beginner to understand without jargon?
   - **Relevance**: Does it directly answer the user's question?
   - **Analogies**: Does it use simple, real-world examples?
   - **Follow-up Question**: Does it ask a helpful question about financial goals?
   - **Persona Consistency**: Does the tone match the requested persona (*Friendly* or *Academic*)?

---

## 🏗️ Simple Architecture Overview

Think of the system as two main parts:

```
[ User Question ] 
       │
       ▼
 🤖 1. Financial Advisor (AI)
       │ (Generates friendly advice)
       ▼
 ⚖️ 2. AI Judge Framework (DeepEval)
       │ (Evaluates Accuracy, Clarity, Tone, etc.)
       ▼
 📊 Final Scores & Report
```

---

## ⚙️ How It Works (Step-by-Step)

1. **Setting the Persona**: You choose how the advisor behaves (e.g., a *Friendly* advisor who uses simple language, or an *Academic* advisor who uses professional terms).
2. **Asking a Question**: You submit a financial query, such as advice on starting small investments.
3. **Getting Advice**: The AI Financial Advisor drafts a tailored response.
4. **Evaluating Quality**: **DeepEval** tests the response against custom rules to ensure the user receives accurate, friendly, and helpful guidance.

---

## 🛠️ How Things Are Implemented

The implementation is kept simple and clean in `app.py`:

- **Environment Setup (`.env`)**: Safely stores your NVIDIA API credentials so your code stays secure.
- **NVIDIA AI Connection**: Uses NVIDIA's cloud models (`nvidia/nemotron-3-nano-30b-a3b`) to generate both the advice and the evaluation.
- **DeepEval Integration**: Automatically connects to the API via environment settings (`OPENAI_BASE_URL` and `OPENAI_API_KEY`) without needing complicated class structures.

---

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Add Your API Key**:
   Create a `.env` file in the project folder:
   ```env
   NVIDIA_API_KEY=your_nvidia_api_key_here
   ```

3. **Run the Advisor & Evaluator**:
   ```bash
   python app.py
   ```

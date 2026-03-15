# 🧠 Multi-Agent RAG AI System

A multi-agent AI system powered by CrewAI and RAG (Retrieval-Augmented Generation) 
that provides four specialized AI-powered tools in one interface.

## 🚀 Features

The system includes four modules:

| Module | Description |
|--------|-------------|
| 🦉 AI Question Solving System | Analyzes student questions, grades answers, and generates detailed reports |
| 💬 GPT-4o ChatBox | Direct conversational interface with GPT-4o |
| 💻 Leetcode Solver | Solves coding problems with explanation and optimized code |
| 📄 Thesis Helper | Assists with academic research and paper analysis |

## 🧩 System Architecture
```
User Input
     ↓
Streamlit UI
     ↓
CrewAI Multi-Agent Orchestration
     ↓
┌─────────────────────────────────────┐
│  Head Teacher Agent (Manager)       │
│  Textbook Analyst Agent             │
│  Homework Grader Agent              │
│  Error Question Organizer Agent     │
│  Report Writer Agent                │
└─────────────────────────────────────┘
     ↓
RAG (ChromaDB + Embeddings)
     ↓
Final Report (Markdown)
```

## ⚙️ How It Works

### AI Question Solving System
1. Student enters a question and their answer
2. **Head Teacher** coordinates all agents
3. **Textbook Analyst** identifies the relevant chapter
4. **Homework Grader** checks the answer and explains mistakes
5. **Error Question Organizer** finds similar practice questions
6. **Report Writer** generates a complete Markdown report

### Leetcode Solver
1. User enters a LeetCode problem
2. **Problem Analyst** breaks down the problem
3. **Program Designer** writes optimized Python code
4. **Report Writer** generates solution with explanation

## 🛠️ Tech Stack

- **Python** — Core language
- **Streamlit** — Web UI
- **CrewAI** — Multi-agent orchestration
- **LangChain** — LLM toolkit
- **ChromaDB** — Vector database for RAG
- **OpenAI GPT-4o** — Language model
- **pdfplumber** — PDF document loading

## 📦 Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/multi-agent-rag-system.git
cd multi-agent-rag-system

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## 🔑 Environment Setup

Create a `.env` file in the root folder:
```
OPENAI_API_KEY=your_api_key_here
```

## ▶️ Run the App
```bash
streamlit run serve.py
```

Open browser at `http://localhost:8501`

## 📊 Performance Results

### AI Question Solving System (GPT-4o with RAG)
- Non-calculation questions: **7/7 correct**
- Calculation questions: **4/7 correct**

### Leetcode Solver (GPT-4o with RAG)
- Easy: **9/10 correct**
- Medium: **8/10 correct**
- Hard: **1/5 correct**

## 🎯 Example Usage

**Question:** What are the three primary colors of light?  
**Options:** A. Red, Green, Blue  B. Red, Yellow, Blue  
**Your Answer:** (B)

**System Output:**
- ✅ Correct answer: (A)
- 📖 Chapter: Optics — Light and Color
- 💡 Explanation: Primary colors of light are Red, Green, and Blue (RGB)
- 📝 Similar practice questions included

## 🔮 Future Improvements

- [ ] Add more document sources for RAG
- [ ] Support for more subjects
- [ ] Self-RAG implementation
- [ ] Web search integration
- [ ] Async agent execution

## 📚 References

- [CrewAI](https://www.crewai.com/)
- [LangChain](https://www.langchain.com/)
- [Streamlit](https://streamlit.io/)
- [ChromaDB](https://www.trychroma.com/)

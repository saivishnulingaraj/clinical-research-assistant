# Streamlit Chat UI

A chat interface for the clinical-research-assistant API.

## Features

- 💬 Chat history with conversation context
- 📌 `[doc:section]` citation badges on every answer
- ⚠️ Clear "insufficient evidence" banner for refused questions
- 🔍 Expandable agent trace (research → summarize → respond)
- 📊 Per-answer stats: latency, cost, confidence, token count
- ⚡ Session totals (questions asked, cumulative cost, avg latency)
- 🖱️ One-click example questions in the sidebar

## Run locally

```bash
# Terminal 1 — API
uvicorn cra.api.app:app --reload

# Terminal 2 — UI
pip install streamlit httpx
streamlit run ui/app.py
```

Open **http://localhost:8501** in your browser.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `CRA_API_URL` | `http://localhost:8000` | FastAPI backend URL |

## Screenshot

The UI shows the chat on the right and a sidebar with:
- API health status and provider
- Session stats (questions, cost, avg latency)
- Example questions (click to send)
- Clear chat button

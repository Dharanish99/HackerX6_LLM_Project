# HackRx 6.0 document Q&A prototype
This project explores retrieval-augmented Q&A for large documents. Its [FastAPI module](../app.py) loads and chunks documents from URLs, uses Chroma-backed retrieval, and connects to Ollama for generation.
## Demo
Use a controlled non-sensitive fixture URL and an Ollama model configured for the demo. Install the Python [dependencies](../requirements.txt), review the runtime settings, and start `uvicorn app:app`. The implemented request route is `POST /api/v1/hackrx/run`.
## What to explain
Walk through one question from retrieval to model response. Show what happens when the relevant passage is missing. Check the relationship to Pacham and the submitted team name before adding attribution.
[HackRx 6.0 organizer listing](https://unstop.com/hackathons/hackrx-60-bajaj-finserv-1514382/amp)

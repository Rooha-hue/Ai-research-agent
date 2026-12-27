
# AI Research Agent

Single CrewAI agent that searches DuckDuckGo and writes a report using Groq (`openai/gpt-oss-120b`), with a Streamlit UI.

## Deploy
1. Get a free API key at https://console.groq.com/keys
2. Upload these files to a GitHub repository.
3. At https://share.streamlit.io click **Create app**, pick the repo, and set the main file to `app.py`.
4. Under **Advanced settings**, choose **Python 3.12** and add this secret:
   ```
   GROQ_API_KEY = "your_key_here"
   ```
5. Click **Deploy**.

Never put your API key in the code or on GitHub.

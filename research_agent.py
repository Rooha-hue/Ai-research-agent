from datetime import date

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=5, backend="duckduckgo")
    except Exception as error:
        return f"Search failed: {error}"

    if not results:
        return "No results found. Try a different query."

    # Short snippets keep us inside Groq's free tokens-per-minute limit
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    """Run a single CrewAI agent and return the report as Markdown."""
    # Groq offers an OpenAI-compatible API, so CrewAI's built-in
    # OpenAI provider works and LiteLLM is not needed.
    llm = LLM(
        model="openai/gpt-oss-120b",
        provider="openai",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        max_retries=5,
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Write an accurate, clear research report on the given topic",
        backstory=(
            "You are a careful researcher. You search before writing, "
            "use only facts found in search results, and never invent sources."
        ),
        tools=[web_search],
        llm=llm,
        max_iter=6,
        allow_delegation=False,
        verbose=False,
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use web_search 2 or 3 times with different queries, "
            "then write the report."
        ),
        expected_output=(
            "A Markdown report of 500-700 words with these sections: Title, "
            "Introduction, Key Findings, Challenges, Conclusion, and Sources "
            "(only URLs returned by web_search)."
        ),
        agent=researcher,
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff(inputs={"topic": topic, "today": date.today().isoformat()})
    return result.raw

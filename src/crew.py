from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from crewai import Agent, Task, Crew, Process

from shared.llm_factory import get_crewai_llm
from shared.config import settings

from agent_researcher.src.tools import web_search, scrape_webpage  # type: ignore


def run_pipeline_crewai(
    topic: str,
    content_format: str = "blog",
    summary_style: str = "bullets",
    language: str = "en",
) -> dict[str, str]:
    llm = get_crewai_llm()

    researcher = Agent(
        role="Senior Research Analyst",
        goal="Find accurate, comprehensive information about the given topic.",
        backstory=(
            "Expert research analyst with 15 years of experience. "
            "You find credible sources and present findings clearly with citations."
        ),
        tools=[web_search, scrape_webpage],
        llm=llm,
        max_iter=settings.RESEARCHER_MAX_ITER,
        verbose=settings.RESEARCHER_VERBOSE,
        allow_delegation=False,
    )

    summarizer = Agent(
        role="Expert Content Summarizer",
        goal="Distil research findings into a concise, accurate summary.",
        backstory=(
            "Specialist in transforming complex research into accessible summaries. "
            f"Preferred style: {summary_style}."
        ),
        tools=[],
        llm=llm,
        verbose=settings.RESEARCHER_VERBOSE,
        allow_delegation=False,
    )

    generator = Agent(
        role="Creative Content Writer",
        goal=f"Transform summaries into publication-ready {content_format} content.",
        backstory=(
            "Award-winning content strategist who crafts engaging content "
            "tailored to different platforms and audiences."
        ),
        tools=[],
        llm=llm,
        verbose=settings.RESEARCHER_VERBOSE,
        allow_delegation=False,
    )

    research_task = Task(
        description=(
            f"Research the topic: **{topic}**\n\n"
            "1. Search the web for recent, relevant information\n"
            "2. Scrape 2-3 key pages for detailed content\n"
            "3. Identify main findings, statistics, and expert opinions\n"
            "4. Note all sources"
        ),
        expected_output=(
            "Structured research report with: executive summary, key findings "
            "(with sources), statistics, expert opinions, and source URLs."
        ),
        agent=researcher,
    )

    summarize_task = Task(
        description=(
            f"Summarize the research findings in '{summary_style}' style.\n"
            f"Target length: ~{settings.SUMMARIZER_MAX_WORDS} words.\n"
            "Preserve all key facts and statistics."
        ),
        expected_output=(
            f"Concise summary in '{summary_style}' style (~{settings.SUMMARIZER_MAX_WORDS} words) "
            "covering all essential points from the research."
        ),
        agent=summarizer,
        context=[research_task],
    )

    content_task = Task(
        description=(
            f"Create a {content_format} post about '{topic}' based on the summary.\n"
            f"Language: {language}\n"
            f"Format: {content_format}"
        ),
        expected_output=(
            f"Complete, publication-ready {content_format} content "
            "ready to publish without additional editing."
        ),
        agent=generator,
        context=[summarize_task],
    )

    crew = Crew(
        agents=[researcher, summarizer, generator],
        tasks=[research_task, summarize_task, content_task],
        process=Process.sequential,
        verbose=settings.RESEARCHER_VERBOSE,
    )

    crew.kickoff()

    return {
        "research": str(research_task.output.raw) if research_task.output else "",
        "summary": str(summarize_task.output.raw) if summarize_task.output else "",
        "content": str(content_task.output.raw) if content_task.output else "",
    }

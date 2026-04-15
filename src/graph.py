from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import TypedDict, Annotated
import operator

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from shared.llm_factory import get_llm
from shared.config import settings
from agent_researcher.src.tools import web_search, scrape_webpage, extract_sources  # type: ignore


class PipelineState(TypedDict):
    topic: str
    content_format: str
    summary_style: str
    language: str
    research: str
    summary: str
    content: str
    messages: Annotated[list[BaseMessage], operator.add]


def research_node(state: PipelineState) -> PipelineState:
    topic = state["topic"]
    llm = get_llm()
    llm_with_tools = llm.bind_tools([web_search, scrape_webpage])

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a Senior Research Analyst. "
            "Research the given topic thoroughly using web search and scraping. "
            "Return a structured report with key findings, statistics, and sources."
        )),
        ("human", f"Research this topic: {topic}"),
    ])

    chain = prompt | llm_with_tools
    response = chain.invoke({})

    research_result = _execute_tool_calls(response, llm_with_tools, topic)

    return {
        **state,
        "research": research_result,
        "messages": [HumanMessage(content=f"Research topic: {topic}"),
                     AIMessage(content=research_result)],
    }


def summarize_node(state: PipelineState) -> PipelineState:
    llm = get_llm()
    style = state.get("summary_style", "bullets")
    max_words = settings.SUMMARIZER_MAX_WORDS

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            f"You are an Expert Content Summarizer. "
            f"Summarize in '{style}' style (~{max_words} words). "
            "Preserve key facts and statistics."
        )),
        ("human", f"Summarize this research:\n\n{state['research']}"),
    ])

    response = (prompt | llm).invoke({})
    summary = response.content

    return {
        **state,
        "summary": summary,
        "messages": [AIMessage(content=f"Summary ({style}): {summary[:200]}...")],
    }


def generate_content_node(state: PipelineState) -> PipelineState:
    llm = get_llm()
    fmt = state.get("content_format", "blog")
    lang = state.get("language", "en")

    lang_note = f"Write in {lang} language." if lang != "en" else "Write in English."

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            f"You are a Creative Content Writer. "
            f"Create a {fmt} based on the provided summary. "
            f"{lang_note} Make it publication-ready. "
            "Do not include a references or sources section at the end."
        )),
        ("human", (
            f"Topic: {state['topic']}\n"
            f"Format: {fmt}\n\n"
            f"Summary:\n{state['summary']}"
        )),
    ])

    response = (prompt | llm).invoke({})
    content = response.content

    return {
        **state,
        "content": content,
        "messages": [AIMessage(content=f"Generated {fmt} content")],
    }


def _execute_tool_calls(response, llm_with_tools, topic: str) -> str:
    if not hasattr(response, "tool_calls") or not response.tool_calls:
        return response.content or ""

    tool_map = {
        "web_search": web_search,
        "scrape_webpage": scrape_webpage,
    }

    tool_results = []
    for tc in response.tool_calls:
        tool_fn = tool_map.get(tc["name"])
        if tool_fn:
            result = tool_fn.invoke(tc["args"])
            tool_results.append(f"[{tc['name']}]\n{result}")

    all_results = "\n\n".join(tool_results)
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a Senior Research Analyst. Synthesize the search results into a structured report."),
        ("human", f"Topic: {topic}\n\nSearch Results:\n{all_results}\n\nCreate a structured research report."),
    ])
    final = (final_prompt | get_llm()).invoke({})
    return final.content


def build_pipeline_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("research", research_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("generate", generate_content_node)

    graph.add_edge(START, "research")
    graph.add_edge("research", "summarize")
    graph.add_edge("summarize", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def run_pipeline_graph(
    topic: str,
    content_format: str = "blog",
    summary_style: str = "bullets",
    language: str = "en",
) -> dict[str, str]:
    app = build_pipeline_graph()

    initial_state: PipelineState = {
        "topic": topic,
        "content_format": content_format,
        "summary_style": summary_style,
        "language": language,
        "research": "",
        "summary": "",
        "content": "",
        "messages": [],
    }

    final_state = app.invoke(initial_state)

    sources = extract_sources(final_state["research"])
    content = final_state["content"]
    if sources:
        sources_section = "\n\n---\n**Sources:**\n" + "\n".join(f"- {url}" for url in sources)
        content += sources_section

    return {
        "research": final_state["research"],
        "summary": final_state["summary"],
        "content": content,
    }

from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph, END

from langgraph.types import Overwrite, Send

from operator import add

from langgraph.types import interrupt

from tools import web_search
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from langchain_community.document_loaders import WikipediaLoader
from langchain_tavily import TavilySearch  # updated since filming

class AnalystInputSchema(TypedDict):
    topic: str

class WebSearchOutputSchema(TypedDict):
    topic: str
    search_result: list[str]

from pydantic import BaseModel, Field

class SubtopicsSchema(BaseModel):          # what the LLM must return
    sub_topics: list[str] = Field(description="Short, distinct sub-topic names")

class OverallState(MessagesState):
    topic: str
    sub_topics: list[str]
    topics_info: Annotated[list[str], add]  # experts run in parallel, so their results are appended

class ExpertState(TypedDict):
    topic: str
    sub_topic: str
    topics_info: Annotated[list[str], add]

class ExpertOutputSchema(TypedDict):  # the only key the experts write back to the parent graph
    topics_info: Annotated[list[str], add]

def search_web(state: AnalystInputSchema) -> WebSearchOutputSchema:

    web_search_results = web_search(state["topic"], 5)["results"]
    results_list = [f"# Title: {result['title']} \n ## Content: \n {result['content']}" for result in web_search_results]
    return {"topic": state["topic"], "search_result": results_list}

class Analyst:

    def __init__(self, agent_name: str, memory = True):
        self.agent = ChatOpenAI(model=agent_name)
        self.analyst = StateGraph(OverallState, input_schema=MessagesState)
        self.analyst.add_node("entry_node", self.llm_for_research)
        self.analyst.add_node("search_topic", search_web)
        self.analyst.add_node("enumerate_subtopics", self.enumerate_subtopics)
        self.analyst.add_node("review_subtopics", self.review_subtopics)

        self.expert = StateGraph(ExpertState, output_schema=ExpertOutputSchema)
        self.expert.add_node("search_summarize", self.make_search_summarize)

        self.expert.add_edge(START, "search_summarize")
        self.expert.add_edge("search_summarize", END)

        if memory:
            memory = MemorySaver()
        else: 
            memory = None

        self.expert_graph = self.expert.compile()

        self.analyst.add_node("expert_graph", self.expert_graph)
        self.analyst.add_node("report_generator", self.generate_report)

        self.analyst.add_edge(START, "entry_node")
        self.analyst.add_edge("entry_node", "search_topic")
        self.analyst.add_edge("search_topic", "enumerate_subtopics")
        self.analyst.add_edge("enumerate_subtopics", "review_subtopics")
        self.analyst.add_conditional_edges("review_subtopics", self.continue_to_experts, ["expert_graph"])

        self.analyst.add_edge("expert_graph", "report_generator")
        self.analyst.add_edge("report_generator", END)

        self.analyst_graph = self.analyst.compile(checkpointer=memory)

    def continue_to_experts(self, state: OverallState):
        return [Send("expert_graph", {"topic": state["topic"], "sub_topic": s}) for s in state["sub_topics"]]
        

    def llm_for_research(self, state: MessagesState) -> OverallState:

        """ Extract the research topic from the user's message """

        prompt = (
            "Identify the topic the user wants to research. Return only the topic itself, "
            "as a short noun phrase, without the request wording. Do not add details the user "
            "did not mention. Example: 'tell me about bananas' -> 'bananas'."
        )
        llm = self.agent.with_structured_output(AnalystInputSchema)

        response = llm.invoke([SystemMessage(content=prompt)] + state["messages"])

        # Clear summaries left over from an earlier request in the same thread
        return {"topic": response["topic"], "topics_info": Overwrite([])}

    
    def make_search_summarize(self, state: ExpertState) -> ExpertOutputSchema:

        """ Search the web for one sub-topic and summarize the results """

        topic, sub_topic = state["topic"], state["sub_topic"]

        web_results = search_web({"topic": f"{topic} {sub_topic}"})["search_result"]
        if not web_results:
            return {"topics_info": [f"## {sub_topic}\n\nNo web results found."]}

        prompt = (
            f"Summarize what the web results say about '{sub_topic}', in the context of '{topic}'. "
            "Use only the information in the results."
        )
        response = self.agent.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="\n\n".join(web_results)),
        ])

        return {"topics_info": [f"## {sub_topic}\n\n{response.content}"]}

    def review_subtopics(self, state: OverallState) -> OverallState:

        """ Pause and show the sub-topics in an approve/edit panel """

        # This is the request format that LangChain chat UIs draw as a panel
        answer = interrupt({
            "action_requests": [{
                "name": "review_subtopics",
                "args": {"sub_topics": "\n".join(state["sub_topics"])},
                "description": f"Sub-topics to research about '{state['topic']}'. Edit them, one per line, or approve.",
            }],
            "review_configs": [{
                "action_name": "review_subtopics",
                "allowed_decisions": ["approve", "edit"],
            }],
        })

        # The panel answers {"decisions": [...]}; a plain list or text also works
        if isinstance(answer, dict):
            decision = answer["decisions"][0]
            if decision["type"] == "approve":
                return {}
            answer = decision["edited_action"]["args"]["sub_topics"]

        lines = answer.splitlines() if isinstance(answer, str) else answer
        sub_topics = [line.strip() for line in lines if line.strip()]
        if not sub_topics:  # nothing left to research, so keep the original list
            return {}
        return {"sub_topics": sub_topics}

    def enumerate_subtopics(self, state: WebSearchOutputSchema) -> OverallState:

        prompt = f"You have to look at the results from the web and come up with sub-topics about {state['topic']}"

        llm = self.agent.with_structured_output(SubtopicsSchema)
        context = "\n\n".join(state["search_result"])
        response = llm.invoke([
          SystemMessage(content=prompt),
          HumanMessage(content=context),
        ])
        return {"sub_topics": response.sub_topics}

    def generate_report(self, state: OverallState) -> OverallState:

        """ Combine the experts' summaries into the final report """

        prompt = (
            f"Write a well-structured markdown report about '{state['topic']}', based only on the "
            "sub-topic summaries provided. Include a short introduction, one section per sub-topic "
            "and a conclusion. If a summary has no information, say so instead of filling the gap."
        )
        response = self.agent.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="\n\n".join(state["topics_info"])),
        ])

        return {"messages": [response]}


graph = Analyst(agent_name="gpt-6-luna", memory=False).analyst_graph
    
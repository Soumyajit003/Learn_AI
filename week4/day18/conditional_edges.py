from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class AgentState(TypedDict):
    question: str
    question_type: str
    answer: str


def classify_question(state: AgentState):
    question = state["question"].lower()

    if any(word in question for word in ["calculate", "multiply", "add", "devide", "substract"]):
        return { "question_type": "math"}
    elif any(word in question for word in ["search", "latest", "news"]):
        return {"question_type": "search"}
    else:
        return {"question_type": "general"}


def calculator_node(state: AgentState):
    return {
        "answer": "This question requires mathematical calculation."
    }


def search_node(state: AgentState):
    return {
        "answer": "This question requires web search."
    }


def general_node(state: AgentState):
    return {
        "answer": "This is a general question. An LLM can answer it."
    }


# routing function
def route_question(state: AgentState):
    question_type = state["question_type"]

    if question_type == "math":
        return "calculator"
    elif question_type == "search":
        return "search"
    else:
        return "general"


graph_builder = StateGraph(AgentState)

graph_builder.add_node("calculator", calculator_node)
graph_builder.add_node("search", search_node)
graph_builder.add_node("general", general_node)
graph_builder.add_node("classifier", classify_question)


graph_builder.add_edge(START, "classifier")

graph_builder.add_conditional_edges("classifier", route_question)

graph_builder.add_edge("calculator", END)
graph_builder.add_edge("search", END)
graph_builder.add_edge("general", END)


graph = graph_builder.compile()

result = graph.invoke(
    {
        "question": "hello guys",
        "question_type": "",
        "answer": ""
    }
)

print(result)
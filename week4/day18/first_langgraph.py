from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define the shared state
class MyState(TypedDict):
    question: str
    greet: str
    answer: str


# 2. Create a node
def process_question(state: MyState):
    question = state["question"]

    return {
        "greet": "Hello User, preparing you answer..."
    }

def set_answer(state: MyState):
    print(state["greet"])
    return {
        "answer": "Langgraph is langgraph."
    }

# 3. Create the graph
graph_builder = StateGraph(MyState)

# 4. Add the node
graph_builder.add_node("process", process_question)
graph_builder.add_node("setanswer", set_answer)

# 5. Connect the nodes
graph_builder.add_edge(START, "process")
graph_builder.add_edge("process", "setanswer")
graph_builder.add_edge("setanswer", END)

# 6. Compile the graph
graph = graph_builder.compile()

# 7. Execute the graph
result = graph.invoke(
    {
        "question": "What is Langgraph?",
        "greet": "",
        "answer": ""
    }
)

print(result)
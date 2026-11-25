from typing import List, Annotated, Set
from langgraph.graph import MessagesState
import operator


class State(MessagesState):
    route: str
    retrieved_text: str
    sources: list[dict]
    search_count: Annotated[int, operator.add]
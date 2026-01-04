import operator
from langchain.agents.middleware.types import AgentState
from typing import Annotated

class MASState(AgentState):
    count: Annotated[int, operator.add]
    in_subagent: Annotated[bool, operator.add]  
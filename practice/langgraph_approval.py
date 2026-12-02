from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph,START,END
from langgraph.types import interrupt,Command

import json

from practice.agent_tool_executor import run_add_task_tool


class ApprovalState(TypedDict):
    task_title:str #待添加的任务名称
    approved:bool|None #批准、拒绝或尚未审批  None：等待审批。True：批准。False：拒绝。
    result:str #最终执行结果

def approval_node(state:ApprovalState) ->dict:
    task_title = state["task_title"]
    approved = interrupt(
        {
            "question":"是否添加任务",
            "task_title":task_title
        }
    )

    return { "approved":approved }

def route_after_approval(state:ApprovalState)->str:
    approved = state["approved"]
    if approved is True:
        return "execute"
    elif approved is False:
        return "reject"
    else:
        raise ValueError("Invalid approval decision")

def execute_node(state:ApprovalState)->dict:
    if state["approved"] is not True:
        raise ValueError("Invalid approval decision")
    task_title = state["task_title"]
    tool_call = {
        "id":"call_001",
        "type":"function",
        "function":{
            "name":"add_task",
            "arguments": json.dumps({"title":task_title})
        }
    }
    result = run_add_task_tool(tool_call=tool_call,dry_run=True)
    if result["status"] == "simulated" and result["saved"] is False:
        return {"result": f"任务已模拟添加：{result['title']}，尚未保存。"}
    else:
        raise RuntimeError("Unexpected tool execution result")

def reject_node(state:ApprovalState)->dict:
    return {"result": "用户拒绝，任务未添加。"}

def build_approval_graph():
    builder = StateGraph(ApprovalState)
    builder.add_node("approval",approval_node)
    builder.add_node("execute",execute_node)
    builder.add_node("reject",reject_node)
    builder.add_edge(START,"approval")
    builder.add_conditional_edges("approval",route_after_approval,{"execute":"execute","reject":"reject"})
    builder.add_edge("execute",END)
    builder.add_edge("reject",END)
    graph = builder.compile(checkpointer=InMemorySaver())
    return graph

if __name__ == "__main__":
    graph = build_approval_graph()

    initial_state = {
        "task_title": "学习 LangGraph",
        "approved": None,
        "result": ""
    }

    config = {
        "configurable": {
            "thread_id": "approval-001"
        }
    }
    final_state=graph.invoke(initial_state,config=config)
    print(final_state["__interrupt__"][0].value)
    print(graph.get_state(config=config).next)
    result = graph.invoke(Command(resume=True),config=config)
    print(result)
    print(graph.get_state(config).next)
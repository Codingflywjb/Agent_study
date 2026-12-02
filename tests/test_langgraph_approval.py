from unittest.mock import MagicMock
from langgraph.types import Command

from practice import langgraph_approval
from practice.langgraph_approval import build_approval_graph

def test_approval_accepted(monkeypatch):
    fake_result = {
        "status": "simulated",
        "title": "学习 LangGraph",
        "saved": False
    }
    mock_execute = MagicMock(return_value=fake_result)
    monkeypatch.setattr(langgraph_approval,"run_add_task_tool",mock_execute)
    graph=build_approval_graph()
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
    pause_state = graph.invoke(initial_state,config)
    assert pause_state["__interrupt__"][0].value == {'question': '是否添加任务', 'task_title': '学习 LangGraph'}
    mock_execute.assert_not_called()
    final_state=graph.invoke(Command(resume=True), config=config)
    assert final_state == {'task_title': '学习 LangGraph', 'approved': True, 'result': '任务已模拟添加：学习 LangGraph，尚未保存。'}
    mock_execute.assert_called_once()
    assert mock_execute.call_args.kwargs["dry_run"] is True
    assert graph.get_state(config).next == ()

def test_approval_rejected(monkeypatch):
    fake_result = {
        "status": "simulated",
        "title": "学习 LangGraph",
        "saved": False
    }
    mock_execute = MagicMock(return_value=fake_result)
    monkeypatch.setattr(langgraph_approval,"run_add_task_tool", mock_execute)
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
    pause_state = graph.invoke(initial_state, config)
    assert pause_state["__interrupt__"][0].value == {'question': '是否添加任务', 'task_title': '学习 LangGraph'}
    final_state = graph.invoke(Command(resume=False), config=config)
    assert final_state["approved"] is False
    assert final_state["result"] == "用户拒绝，任务未添加。"
    mock_execute.assert_not_called()
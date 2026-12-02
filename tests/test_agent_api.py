from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from openai import APITimeoutError
from practice.agent_api import create_app



def test_agent_chat_api(tmp_path):
    mock_client = MagicMock()
    response = MagicMock()
    response.choices[0].message.content = "收到"
    response.choices[0].message.tool_calls = None
    mock_client.chat.completions.create.return_value = response
    db_path = str(tmp_path / "agent_api.sqlite")
    app = create_app(mock_client,db_path)
    http_client = TestClient(app)
    result = http_client.post(
    "/agent/chat",
    json={
        "user_id": "user-A",
        "session_id": "chat-001",
        "message": "你好"
    }
)
    assert result.status_code == 200
    data = result.json()

    assert data["session_id"] == "chat-001"
    assert data["reply"] == "收到"
    assert data["message_count"] == 2
    mock_client.chat.completions.create.assert_called_once()

    result_2 = http_client.post(
    "/agent/chat",
    json={
        "user_id": "user-A",
        "session_id": "chat-001",
        "message": "我刚才说了什么？"
    }
)
    assert result_2.status_code == 200
    data_2=result_2.json()
    assert data_2["session_id"] == "chat-001"
    assert data_2["reply"] == "收到"
    assert data_2["message_count"] == 4

    assert mock_client.chat.completions.create.call_count == 2

def test_agent_chat_invalid_request(tmp_path):
    mock_client = MagicMock()
    db_path = str(tmp_path / "agent_api.sqlite")
    app = create_app(mock_client,db_path)
    http_client = TestClient(app)
    response = http_client.post(
        "/agent/chat",
        json={
            "user_id": "user-A",
            "session_id": "chat-001",
            "message": "   "
        }
    )

    assert response.status_code == 422
    mock_client.chat.completions.create.assert_not_called()

def test_agent_chat_timeout(tmp_path):
    mock_client=MagicMock()
    mock_client.chat.completions.create.side_effect = (
        APITimeoutError(request=MagicMock())
    )
    db_path = str(tmp_path / "agent_api.sqlite")
    app = create_app(mock_client,db_path)
    http_client = TestClient(app)
    response = http_client.post(
        "/agent/chat",
        json={
            "user_id": "user-A",
            "session_id": "chat-001",
            "message": "你好"
        }
    )
    assert response.status_code == 504
    data = response.json()
    assert data["detail"] == "大模型服务响应超时"
    mock_client.chat.completions.create.assert_called_once()

def test_agent_session_query(tmp_path):
    mock_client = MagicMock()
    fake_response = MagicMock()
    fake_response.choices[0].message.content = "收到"
    fake_response.choices[0].message.tool_calls = None
    mock_client.chat.completions.create.return_value = fake_response
    db_path = str(tmp_path / "agent_api.sqlite")
    app = create_app(mock_client, db_path)
    http_client = TestClient(app)
    response = http_client.post(
        "/agent/chat",
        json={
            "user_id": "user-A",
            "session_id": "chat-001",
            "message": "你好"
        }
    )
    check = http_client.get(
        "/agent/sessions/chat-001",
        params={"user_id": "user-A"}
    )
    assert response.status_code == 200
    assert check.json() == {
        "session_id": "chat-001",
        "message_count": 2,
        "last_content": "收到",
        "finished": True
    }
    check_test = http_client.get(
        "/agent/sessions/chat-001",
        params={"user_id": "user-B"}
    )
    assert check_test.status_code == 404
    mock_client.chat.completions.create.assert_called_once()
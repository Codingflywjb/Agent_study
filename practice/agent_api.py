from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field, field_validator
from openai import APITimeoutError,APIConnectionError
import sqlite3
from fastapi import FastAPI,HTTPException
from practice.langgraph_llm import invoke_user_session, make_session_config, build_agent_graph, summarize_thread


class ChatRequest(BaseModel):
    user_id:str = Field(min_length=1)
    session_id:str = Field(min_length=1)
    message:str = Field(min_length=1,max_length=4000)
    @field_validator("user_id","session_id","message")
    @classmethod
    def validate_non_empty(cls,value:str)->str:
        value = value.strip()
        if not value:
            raise ValueError("该项不能为空")
        return value

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    message_count: int


class SessionResponse(BaseModel):
    session_id: str
    message_count : int
    last_content: str | None
    finished: bool

def create_app(client,db_path:str) -> FastAPI:
    app = FastAPI()

    @app.post("/agent/chat",response_model=ChatResponse)
    def chat(request:ChatRequest):
        try:
            messages = invoke_user_session(client,db_path,request.user_id,request.session_id,request.message)
        except APITimeoutError:
            raise HTTPException(status_code = 504,detail="大模型服务响应超时")
        except APIConnectionError:
            raise HTTPException(status_code=502,detail="大模型服务暂时不可用")
        except sqlite3.Error:
            raise HTTPException(status_code=500,detail="会话存储异常")
        response = ChatResponse(session_id=request.session_id, reply=messages[-1].content, message_count=len(messages))
        return response

    @app.get("/agent/sessions/{session_id}",response_model=SessionResponse)
    def get_session(session_id: str, user_id:str):
        config = make_session_config(user_id=user_id,session_id=session_id)
        # from_conn_string(...)	根据数据库路径创建 Checkpointer 上下文
        # "agent_checkpoints.sqlite"	SQLite 数据库文件路径
        with SqliteSaver.from_conn_string(db_path) as saver:
            graph = build_agent_graph(client,tools=[],checkpointer=saver)
            response=summarize_thread(graph=graph,config=config)
            if response["message_count"] == 0:
                raise HTTPException(status_code=404,detail="会话不存在")
            session_response = {
                "session_id" : session_id,
                **response
            }
            return session_response
    return app
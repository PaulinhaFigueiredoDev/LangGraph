from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
from langchain_core.runnables.graph import MermaidDrawMethod
from dotenv import load_dotenv
import os

# 1 - Definicao da API key - .env
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

# 2 - Definicao do modelo - LLM
llm_model = ChatGroq (model="openai/gpt-oss-20b", api_key=API_KEY)

# 3 - Definicao do grafo - StateGraph  
class GraphState(BaseModel):
    input: str
    output: str

# 4 - Funcao de resposta do modelo - LLM
def responder(state):
    input_message = state.input
    response = llm_model.invoke([HumanMessage(content=input_message)])
    return GraphState(
        input=state.input, 
        output=response.content
    )

# 5 - Criacao do grafo - StateGraph
graph = StateGraph(GraphState)
graph.add_node("responder", responder)
graph.set_entry_point("responder")
graph.set_finish_point("responder")

# 6 - Compilando o grafo - StateGraph
export_graph = graph.compile()

# 7 - Visualizando o grafo - StateGraph
png_bytes = export_graph.get_graph().draw_mermaid_png(
        draw_method=MermaidDrawMethod.API
)
with open("diagrama_grafo_de_resposta.png", "wb") as f:
    f.write(png_bytes)
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# 1 - Definicao da API key - .env
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

# 2 - Definicao do modelo - LLM
llm_model = ChatGroq (model="openai/gpt-oss-20b", api_key=API_KEY)

# 3 - Definicao do grafo - StateGraph  
class GraphState(BaseModel): # instancia do grafo
    input: str # especifica o tipo de dado que sera recebido como input
    output: str # especifica o tipo de dado que sera recebido como output

# 4 - Funcao de resposta do modelo - LLM
def responder(state): # funcao que recebe o estado do grafo como parametro
    input_message = state.input # acessa o valor do input no estado
    response = llm_model.invoke([HumanMessage(content=input_message)]) # invoca o modelo LLM com a mensagem de input
    return GraphState( # retorna um novo estado do grafo com o input e output atualizados
        input=state.input, 
        output=response.content
    )

# 5 - Criacao do grafo - StateGraph
graph = StateGraph(GraphState) # cria uma instancia do grafo com o estado definido
graph.add_node("responder", responder) # adiciona um nó ao grafo com a função de resposta
graph.set_entry_point("responder") # define o ponto de entrada do grafo como o nó "responder"
graph.set_finish_point("responder") # define o ponto de saída do grafo como o nó "responder"

# 6 - Compilando o grafo - StateGraph
export_graph = graph.compile() # compila o grafo para que possa ser executado

# 7 - Testando o agente 
if __name__ == "__main__": # verifica se o script está sendo executado diretamente
      result = export_graph.invoke(GraphState(input="Quem descobriu a america?", output="")) # invoca o grafo com um estado inicial contendo a pergunta "Quem descobriu a america?" e um output vazio
      print(result)

    # Visualizar o grafo
    # graph.visualize("graph.png")
      print(export_graph.get_graph().draw_mermaid())
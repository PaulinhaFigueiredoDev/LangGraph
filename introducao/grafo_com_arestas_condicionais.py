from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
from langchain_core.runnables.graph import MermaidDrawMethod
from dotenv import load_dotenv
import os

# 1 - Carrega API key do arquivo .env
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

# 2 - Definicao do modelo - LLM
llm_model = ChatGroq (model="openai/gpt-oss-20b", api_key=API_KEY)

# 3 - Definicao do estado do graph
class GraphState(BaseModel):
    input: str
    output: str
    tipo: str = None

# 4 - Função de Classificação
def realizar_calculo(state: GraphState) -> GraphState:
    return GraphState(
        input=state.input,
        output="Resposta do cálculo ficticio: 42"
    )

# 5 - Função para responder perguntas normais
def responder_curiosidades(state: GraphState) -> GraphState:
    response = llm_model.invoke([HumanMessage(content=state.input)])
    return GraphState(
        input=state.input,
        output=response.content
    )

# 6 - Função para tratar perguntas nao conhecidas
def responder_error(state: GraphState) -> GraphState:
    return GraphState(
        input=state.input,
        output="Desculpe, não entendi a pergunta."
    )

# 7 - Função de classificação dos nodes
def classificar(state: GraphState) -> GraphState:
    perguntar = state.input.lower()
    if any(palavra in perguntar for palavra in ["soma", "quanto é", "+", "calcular"]):
        state.tipo = "calculo"
    elif any(palavra in perguntar for palavra in ["quem", "onde", "quando", "por que", "qual"]):
        state.tipo = "curiosidade"
    else:
        state.tipo = "desconhecido"
    return GraphState(input=state.input,
                      output="",
                      tipo=state.tipo      
        )

# 8 - Criando o Graph e Adicionando os Nodes
graph = StateGraph(GraphState)
graph.add_node("classificar", classificar)
graph.add_node("realizar_calculo", realizar_calculo)
graph.add_node("responder_curiosidades", responder_curiosidades)
graph.add_node("responder_erro", responder_error)

# 9 - Adicionando condicionais 
graph.add_conditional_edges(
    "classificar",
    lambda state: {
        "calculo": "realizar_calculo",
        "curiosidade": "responder_curiosidades",
        "desconhecido": "responder_erro"
      }[state.tipo]
)

# 10 - Definindo entrada e saida e compilacao
graph.set_entry_point("classificar")
graph.set_finish_point(["realizar_calculo", "responder_curiosidades", "responder_erro"])
export_graph = graph.compile()

# 11 - Testando o Projeto
if __name__ == "__main__":
    exemplos = [
        "Quanto é 10 + 5?",
        "Quem inventou a lampada?",
        "Me diga um comando especial" 
    ]
    for exemplo in exemplos:
        result = export_graph.invoke(GraphState(input=exemplo, output=""))
        print(f"Pergunta: {exemplo}\nResposta: {result['output']}\n")

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_core.tools import tool
from dotenv import load_dotenv
import os

# 1 - Definicao da API key - .env
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

# 2 - Definicao do modelo - LLM
llm_model = ChatGroq (model="openai/gpt-oss-20b", api_key=API_KEY)

# 3 - Define o prompt do sistema
system_prompt = """
Você é um assistente. Se o usuário pedir contas, use a ferramenta 'somar'. Caso contrário, apenas responda normalmente.
"""

# 4 - Definindo a (tool)ferramenta de somar
@tool("somar") # usa a decorator @tool para registrar a função como uma ferramenta
def somar (valores: str) -> str: 
    """Soma dois números separados por virgula"""
    try:
        a, b = map(float, valores.split(",")) # divide a string em dois números e converte para float
        return str(a + b)
    except Exception as e: # captura qualquer exceção e retorna uma mensagem de erro
        return f"Erro ao somar: {str(e)}"

# 5 - Criacao do Agente
tools = [somar] # cria uma lista de ferramentas disponíveis para o agente
agent = create_agent( # cria o agente com o modelo, ferramentas e prompt do sistema
    model=llm_model,
    tools=tools,
    system_prompt=system_prompt
)

export_agent = agent # exporta o agente para ser usado em outros módulos

# 6 - Extrair a resposta final
def extrair_resposta_final(result): # extrai a resposta final do resultado do agente
    ai_messages = [m for m in result ["messages"] if isinstance(m, AIMessage) and m.content]
    if ai_messages:
        return ai_messages[-1].content
    else:
        return "Nenhuma resposta final encontrada."

# 7 - Testando o agente
if __name__ == "__main__":
    entrada1 = HumanMessage(content="Quanto é o 8 + 5?")
    result1 = export_agent.invoke({"messages": [entrada1]})
    resposta_texto_1 = extrair_resposta_final(result1)
    print("Resposta 1:", resposta_texto_1)
    print()

    entrada2 = HumanMessage(content="Quem pintou a Monalisa?")
    result2 = export_agent.invoke({"messages": [entrada2]})
    resposta_texto_2 = extrair_resposta_final(result2)
    print("Resposta 2:", resposta_texto_2)
    print()

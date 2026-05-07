import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# 1. Configuración de entorno
load_dotenv()

# 2. Modelo local (Mistral vía Ollama)
llm = ChatOllama(model="mistral", temperature=0)

# 3. Herramienta de búsqueda (Configurada para fuentes técnicas)
# Tavily permite filtrar búsquedas. Aquí configuramos una herramienta general
# que el agente usará para consultar Google Patents y blogs como "Engineering at Meta", etc.
search_tool = TavilySearchResults(
    max_results=5,
    search_depth="advanced",
    include_domains=["patents.google.com", "techcrunch.com", "medium.com/engineering"]
)

# 4. Prompt de Sistema (Define la personalidad del Monitor)
system_prompt = """Eres un Analista de Innovación Tecnológica Senior. 
Tu objetivo es detectar tecnologías disruptivas comparando:
1. Patentes recientes (señales tempranas de I+D).
2. Blogs de ingeniería (implementaciones y retos técnicos).

Para cada hallazgo, evalúa si es una 'Mejora Incremental' o una 'Disrupción Potencial'.
Si detectas algo que afecte al sector, genera una alerta detallada."""

# 5. Creación del Agente
tools = [search_tool]
agent_executor = create_react_agent(llm, tools, state_modifier=system_prompt)

# 6. Ejecución de un escaneo de ejemplo
query = """Analiza patentes recientes de 'Solid State Batteries' y compáralas con 
artículos técnicos de blogs de ingeniería de 2025/2026. ¿Hay alguna disrupción inminente?"""

print("--- Iniciando Monitor de Innovación ---")
for chunk in agent_executor.stream(
    {"messages": [HumanMessage(content=query)]}
):
    if "agent" in chunk:
        print(chunk["agent"]["messages"][0].content)
    elif "tools" in chunk:
        print("🔍 Consultando bases de datos de patentes y blogs...")
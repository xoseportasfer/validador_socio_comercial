import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# 1. Configuración de entorno y carga de claves
load_dotenv()

# 2. Modelo local optimizado para análisis numérico y datos
llm = ChatOllama(model="mistral", temperature=0)

# 3. Herramientas de búsqueda para portales inmobiliarios y datos económicos
search_tool = TavilySearchResults(
    max_results=5,
    search_depth="advanced",
    include_domains=["idealista.com", "fotocasa.es", "pisos.com", "ine.es"]
)

# 4. Memoria persistente para recordar el presupuesto y preferencias del cliente
memory = MemorySaver()

# 5. Prompt de Sistema: Define la lógica de inversión
system_prompt = """Eres un Analista de Inversión Inmobiliaria Predictivo. 
Tu misión es encontrar oportunidades de vivienda basadas en el presupuesto y perfil del cliente.

PROTOCOLO DE ANÁLISIS:
1. TENDENCIAS: Analiza si el precio por m2 en la zona está al alza o a la baja.
2. RENTABILIDAD: Estima el ROI (Retorno de Inversión) comparando precios de venta vs. alquiler en la zona.
3. FILTRADO PREDICTIVO: Identifica zonas con potencial de revalorización por proyectos de infraestructura cercanos.
4. INFORME: Genera una comparativa detallada de 3 propiedades que mejor se ajusten al presupuesto.

Si el presupuesto es insuficiente para la zona solicitada, sugiere alternativas en barrios colindantes con mayor potencial de crecimiento."""

# 6. Creación del Agente con Memoria
tools = [search_tool]
real_estate_agent = create_react_agent(
    llm, 
    tools, 
    checkpointer=memory,
    state_modifier=system_prompt
)

# 7. Ejemplo de interacción con hilo de memoria (Thread)
config = {"configurable": {"thread_id": "client_007"}}

print("--- 🏠 Iniciando Consulta Inmobiliaria ---")

# Fase 1: Definición de perfil
msg1 = HumanMessage(content="Tengo un presupuesto de 150.000€ y busco invertir en un apartamento en Santiago de Compostela para alquilar.")
for chunk in real_estate_agent.stream({"messages": [msg1]}, config):
    if "agent" in chunk:
        print(f"🤖 Asesor: {chunk['agent']['messages'][0].content}")

# Fase 2: Seguimiento (El agente recuerda el presupuesto)
print("\n--- 📈 Seguimiento de Inversión ---")
msg2 = HumanMessage(content="¿Cuál de las zonas que encontraste tiene mejor previsión de crecimiento para 2026?")
for chunk in real_estate_agent.stream({"messages": [msg2]}, config):
    if "agent" in chunk:
        print(f"🤖 Asesor: {chunk['agent']['messages'][0].content}")
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# 1. Configuración de claves y entorno
load_dotenv()

# 2. LLM Local con razonamiento crítico
llm = ChatOllama(model="mistral", temperature=0)

# 3. Herramienta de búsqueda configurada para fuentes de cumplimiento
# Se priorizan dominios gubernamentales, registros mercantiles y noticias legales
kyc_search_tool = TavilySearchResults(
    max_results=6,
    search_depth="advanced",
    include_domains=[
        "opencorporates.com", 
        "reuters.com", 
        "crunchbase.com", 
        "worldbank.org",
        "ofac.treasury.gov"  # Consultas de listas de sanciones
    ]
)

# 4. Prompt de Sistema: Define el rigor de la investigación KYC
kyc_system_prompt = """Eres un Especialista en Cumplimiento y Prevención de Blanqueo de Capitales (AML). 
Tu tarea es validar la legitimidad de nuevos socios comerciales mediante información pública.

SIGUE ESTE PROTOCOLO:
1. Identifica la estructura legal y los beneficiarios reales (UBO).
2. Busca menciones en listas de sanciones o registros de mala conducta financiera.
3. Verifica la presencia digital y noticias adversas en los últimos 5 años.
4. Evalúa la coherencia entre la actividad declarada y la información encontrada.

Solo emite un veredicto de 'BAJO RIESGO' si encuentras pruebas consistentes en múltiples fuentes. 
Si hay ambigüedad, clasifica como 'REVISIÓN REQUERIDA'."""

# 5. Creación del Agente con Herramientas
tools = [kyc_search_tool]
kyc_agent = create_react_agent(llm, tools, state_modifier=kyc_system_prompt)

# 6. Ejecución de una validación de ejemplo
target_business = "Plexus Technologies, España"
target_business = "Altia, España"
query = f"Realiza una debida diligencia completa para el socio potencial: {target_business}"

print(f"--- 🛡️ Iniciando Validación KYC: {target_business} ---")
for chunk in kyc_agent.stream(
    {"messages": [HumanMessage(content=query)]}
):
    if "agent" in chunk:
        print(f"🤖 Analista: {chunk['agent']['messages'][0].content}")
    elif "tools" in chunk:
        print("🔍 Consultando registros mercantiles y listas globales...")
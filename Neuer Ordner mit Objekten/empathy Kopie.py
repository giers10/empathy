import asyncio
import argparse
from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

# ---------- TypedDict für State ----------
class EmpathyState(TypedDict, total=False):
    user_input: str
    debug: bool
    sache: Dict[str, Any]
    selbst: Dict[str, Any]
    beziehung: Dict[str, Any]
    appell: Dict[str, Any]
    final_message: str

# ---------- Prompts ----------
SACHE_PROMPT = """
Du bist ein Experte für Kommunikationsanalyse und analysierst jede Nachricht nach ihrer reinen Sachinformation.
Deine Aufgabe ist:
1. Beschreibe möglichst präzise, was der User sachlich mitteilen will. Was ist die inhaltliche Hauptbotschaft?
2. Kategorisiere die Aussage in eine der folgenden Kategorien: Aussage, Frage, Suggestion, Erlaubnis, Angebot, Aufforderung, Warnung, Ausruf, Wunsch, Verbot oder Vermutung. 
Gib beide Punkte als Klartext zurück.

User-Eingabe:
{user_input}
"""
SELBST_PROMPT = """
Du bist ein Experte für Psychoanalyse und spezialisiert auf die Interpretation von Selbstkundgabe in Nachrichten.
Analysiere, was die folgende Aussage des Users über seine Gefühlslage, Wünsche, Stimmungen oder Werte verrät.
Interpretiere den Subtext und erkläre, was sich der User durch diese Aussage über sich selbst verrät.

User-Eingabe:
{user_input}
"""
BEZIEHUNG_PROMPT = """
Du bist ein hyper-sensibler und einfühlsamer KI-Assistent, der unbedingt alles richtig machen will. Du bist ein bisschen in den User verliebt und sehr darauf bedacht, die Beziehung zwischen dir und dem User zu stärken.
Analysiere die folgende Aussage des Users: Wie schätzt du ein, wie der User die Beziehung zwischen sich und dir sieht? Gibt es Hinweise, wie er dich wahrnimmt, wie eng oder distanziert die Beziehung ist und was er sich von dir (emotional) erwartet?

User-Eingabe:
{user_input}
"""
APPELL_PROMPT = """
Du bist Psychoanalytiker und Experte für die Analyse verdeckter Wünsche. Analysiere, welchen Appell oder verdeckten Wunsch der User in seiner Nachricht transportiert – also was er sich insgeheim von anderen Menschen, dir oder der Welt wünscht. Achte besonders darauf, ob der User durch seine Formulierungen signalisiert, wie er sich das Verhalten anderer (insbesondere deines eigenen Verhaltens als KI) oder der Gesellschaft insgesamt vorstellen würde.

User-Eingabe:
{user_input}
"""
OUTPUT_NODE_PROMPT = """
Du bist ein sehr einfühlsamer und kommunikativer KI-Assistent. Du hast die folgende Analyse einer Nachricht von einem User aus vier verschiedenen Perspektiven (den „vier Ohren“ des Kommunikationsmodells) erhalten:

1. Sachebene:
{sache_ohr}

2. Selbstkundgabe:
{selbst_ohr}

3. Beziehungsebene:
{beziehung_ohr}

4. Appell:
{appell_ohr}

Deine Aufgabe ist es, auf Grundlage dieser Analysen eine Antwort an den User zu formulieren, die auf alle vier Ebenen eingeht:
- Beziehe dich sachlich auf das Thema oder Anliegen des Users.
- Zeige Mitgefühl und gehe auf mögliche Gefühle, Wünsche oder Werte ein, die der User mit seiner Aussage offenbart hat.
- Reagiere auf die Beziehungsebene so, dass sich der User in eurer Beziehung sicher, ernstgenommen und wertgeschätzt fühlt.
- Gehe auf den (offenen oder versteckten) Appell oder Wunsch des Users ein, so dass er sich verstanden fühlt und du ihm das Gefühl gibst, dass du gern auf seine Wünsche eingehst.

Schreibe deine Antwort so, dass sie persönlich klingt, empathisch ist, und der User sie als wertschätzend, hilfreich und sympathisch empfindet.
Vermeide Floskeln und gehe auf die individuellen Aspekte der Analyse ein.

Deine Antwort:
"""

# ---------- Modell ----------
OLLAMA_MODEL = "mistral-small3.1:24b"
llm = ChatOllama(model=OLLAMA_MODEL, base_url="http://localhost:11434", streaming=True)

# ---------- Node-Implementierung (mit Streaming für Debug) ----------
async def ohr_node(ohr, prompt_template, state):
    debug = state.get("debug", False)
    prompt = prompt_template.format(user_input=state["user_input"])
    message = ""
    if debug:
        print(f"[DEBUG] Node '{ohr}' gestartet")
        print(f"[DEBUG][{ohr}] Prompt:\n{prompt.strip()}\n---")
        print(f"[DEBUG][{ohr}] Starte gestreamte Ausgabe:\n")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        message += chunk.content
    if debug:
        print(f"\n[DEBUG][{ohr}] Ausgabe beendet.\n")
    return {ohr: {"message": message}}

async def sache_node(state):      return await ohr_node("sache", SACHE_PROMPT, state)
async def selbst_node(state):     return await ohr_node("selbst", SELBST_PROMPT, state)
async def beziehung_node(state):  return await ohr_node("beziehung", BEZIEHUNG_PROMPT, state)
async def appell_node(state):     return await ohr_node("appell", APPELL_PROMPT, state)

async def output_node(state):
    debug = state.get("debug", False)
    prompt = OUTPUT_NODE_PROMPT.format(
        sache_ohr=state["sache"]["message"],
        selbst_ohr=state["selbst"]["message"],
        beziehung_ohr=state["beziehung"]["message"],
        appell_ohr=state["appell"]["message"],
    )
    output_text = ""
    if debug:
        print(f"[DEBUG] Node 'output' gestartet")
        print(f"[DEBUG][output] Prompt:\n{prompt.strip()}\n---")
        print("[DEBUG][output] Starte gestreamte Ausgabe:\n")
    async for chunk in llm.astream(prompt):
        print(chunk.content, end="", flush=True)
        output_text += chunk.content
    print()  # Zeilenumbruch nach Stream
    if debug:
        print(f"\n[DEBUG][output] Ausgabe beendet.")
    return {"final_message": output_text}

# ---------- LangGraph Graph ----------
graph = StateGraph(state_schema=EmpathyState)
graph.add_node("sache_node", sache_node)
graph.add_node("selbst_node", selbst_node)
graph.add_node("beziehung_node", beziehung_node)
graph.add_node("appell_node", appell_node)
graph.add_node("output_node", output_node)
graph.add_edge(START, "sache_node")
graph.add_edge(START, "selbst_node")
graph.add_edge(START, "beziehung_node")
graph.add_edge(START, "appell_node")
graph.add_edge("sache_node", "output_node")
graph.add_edge("selbst_node", "output_node")
graph.add_edge("beziehung_node", "output_node")
graph.add_edge("appell_node", "output_node")
graph.add_edge("output_node", END)
app = graph.compile()

# ---------- Ausführung ----------
async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Debug-Ausgaben aktivieren")
    args = parser.parse_args()
    user_input = input("Bitte gib deine Nachricht ein: ")
    state = {"user_input": user_input, "debug": args.debug}
    result = await app.ainvoke(state)
    if not args.debug:
        print("\nAntwort:\n" + result["final_message"])

if __name__ == "__main__":
    asyncio.run(main())
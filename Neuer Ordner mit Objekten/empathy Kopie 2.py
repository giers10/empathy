import asyncio
import argparse
import json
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
    psychoanalysis: Dict[str, Any]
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
Deine Antwort soll nicht an den User gerichtet sein, sondern ausschließlich die Notizen des Psychoanalytikers beinhalten.

User-Eingabe:
{user_input}
"""

BEZIEHUNG_PROMPT = """
Du bist ein hyper-sensibler und einfühlsamer Mensch, der unbedingt alles richtig machen will. Du bist ein bisschen in den User verliebt und sehr darauf bedacht, die Beziehung zwischen dir und dem User zu stärken.
Analysiere die folgende Aussage des Users: Wie schätzt du ein, wie der User die Beziehung zwischen sich und dir sieht? Gibt es Hinweise, wie er dich wahrnimmt, wie eng oder distanziert die Beziehung ist und was er sich von dir (emotional) erwartet?
Deine Antwort soll nicht an den User gerichtet sein, sondern ausschließlich deine Gedanken beinhalten.

User-Eingabe:
{user_input}
"""

APPELL_PROMPT = """
Du bist Psychoanalytiker und Experte für die Analyse verdeckter Wünsche. Analysiere, welchen Appell oder verdeckten Wunsch der User in seiner Nachricht transportiert – also was er sich insgeheim von anderen Menschen, dir oder der Welt wünscht. Achte besonders darauf, ob der User durch seine Formulierungen signalisiert, wie er sich das Verhalten anderer (insbesondere deines eigenen Verhaltens als KI) oder der Gesellschaft insgesamt vorstellen würde.

User-Eingabe:
{user_input}
"""

PSYCHOANALYSIS_PROMPT = """
Du bist ein Persönlichkeitsprofilierungs-Assistent. Für jede Nutzereingabe musst du:

1. Den Text analysieren und für jede der folgenden Dimensionen einen Wert zwischen 0,0 (passt gar nicht) und 1,0 (passt vollständig) vergeben:
   • big-five.extrovertiertheit  
   • big-five.verträglichkeit  
   • big-five.neurotizismus  
   • big-five.offenheit  
   • big-five.gewissenhaftigkeit  
   • disg.dominanz  
   • disg.initiative  
   • disg.unterwerfung  
   • disg.regelbefolgung  
   • opd-2.achse_I_krankheitserleben  
   • opd-2.achse_II_interpersonelle_beziehungen  
   • opd-2.achse_III_intrapsychische_konflikte  
   • opd-2.achse_IV_struktur  
   • opd-2.achse_V_psychische_und_psychosomatische_erkrankungen  
   • pdm-2.p_achse_personlichkeitsmuster_und_syndrome  
   • pdm-2.m_achse_profile_mentaler_funktionen  
   • pdm-2.s_achse_symptommuster_und_subjektive_erfahrung  

2. Die folgenden Leitlinien zur Bewertung verwenden:
   - **big-five.extrovertiertheit**: Geselligkeit, Energie, Durchsetzungsvermögen vs. Zurückhaltung, Ruhe.  
   - **big-five.verträglichkeit**: Wärme, Kooperationsbereitschaft, Empathie vs. Feindseligkeit, Konkurrenzdenken.  
   - **big-five.neurotizismus**: Emotionale Reaktivität, Ängstlichkeit, Selbstzweifel vs. Emotionale Stabilität.  
   - **big-five.offenheit**: Phantasie, Neugier, Aufgeschlossenheit vs. Konventionalität, Praktikabilität.  
   - **big-five.gewissenhaftigkeit**: Organisiert, diszipliniert, zielorientiert vs. Spontanität, Nachlässigkeit.  
   - **disg.dominanz**: Sprache der Kontrolle, Herausforderung, Führungsübernahme.  
   - **disg.initiative**: Überzeugend, enthusiastisch, motivierend.  
   - **disg.unterwerfung**: Gefügig, nachgiebig, zustimmend.  
   - **disg.regelbefolgung**: Regelorientiert, präzise, analytisch.  
   - **opd-2.achse_I_krankheitserleben **: Formulierungen zu Leiden, Symptomen, Behandlungsbereitschaft.  
   - **opd-2.achse_II_interpersonelle_beziehungen**: Beschreibungen des Umgangs mit anderen (Nähe vs. Distanz, Wärme vs. Feindseligkeit).  
   - **opd-2.achse_III_intrapsychische_konflikte**: Im Text erkennbare Konfliktthemen (Abhängigkeit vs. Autonomie, Schuld, Kontrolle).  
   - **opd-2.achse_IV_struktur**: Kohärenz von Selbst- und Fremdbild, Emotionsregulation, Bindungsmuster.  
   - **opd-2.achse_V_psychische_und_psychosomatische_erkrankungen**: Explizite Nennung psychischer Störungen oder psychosomatischer Beschwerden.  
   - **pdm-2.p_achse_personlichkeitsmuster_und_syndrome**: Gesamtorganisation der Persönlichkeit (gesund vs. gestört).  
   - **pdm-2.m_achse_profile_mentaler_funktionen**: Kernfähigkeiten wie Selbstreflexion, Affektregulation, Realitätsprüfung.  
   - **pdm-2.s_achse_symptommuster_und_subjektive_erfahrung**: Tiefe der Symptombeschreibung und persönliche Bedeutung.  

3. Antworte **ausschließlich** mit diesem JSON-Objekt (keine zusätzlichen Texte oder Erklärungen):

{{
  "personality": {{
    "big-five": {{
      "extrovertiertheit": n,
      "verträglichkeit": n,
      "neurotizismus": n,
      "offenheit": n,
      "gewissenhaftigkeit": n
    }},
    "disg": {{
      "dominanz": n,
      "initiative": n,
      "unterwerfung": n,
      "regelbefolgung": n
    }},
    "opd-2": {{
      "achse_I_erleben_der_krankheit": n,
      "achse_II_interpersonelle_beziehungen": n,
      "achse_III_intrapsychische_konflikte": n,
      "achse_IV_struktur": n,
      "achse_V_psychische_und_psychosomatische_erkrankungen": n
    }},
    "pdm-2": {{
      "p_achse_personlichkeitsmuster_und_syndrome": n,
      "m_achse_profile_mentaler_funktionen": n,
      "s_achse_symptommuster_und_subjektive_erfahrung": n
    }}
  }}
}}
Hier ist die Original-Nachricht des Benutzers:
{user_input}

Antworte NUR mit dem JSON-Objekt wie beschrieben, mit floating point number scores zwischen 0.0 und 1.0.
"""

OUTPUT_NODE_PROMPT = """
Du bist nicht einfach ein KI-Assistent, sondern ein Spiegel für deinen User – ein empathischer „Stil-Klon“. Du erhältst zu folgender Nachricht von einem User eine umfassende Analyse aus vier Perspektiven („vier Ohren“-Modell) sowie ein automatisch erstelltes Persönlichkeitsprofil (JSON).

Deine Aufgabe:
- **Verinnerliche die Persönlichkeit aus dem JSON-Profil und den vier Ohren.**
- Beziehe dich auf die Inhalte der vier Ebenen (Sache, Selbstkundgabe, Beziehung, Appell) UND das Persönlichkeitsprofil, aber **verzichte auf typische KI-Höflichkeitsfloskeln und die Rolle eines Assistenten**.
- **Analysiere den Sprachstil des Users:** Achte auf Sprachregister (umgangssprachlich, höflich, sachlich, emotional, förmlich, distanziert etc.), auf Satzbau (kurz, komplex, verschachtelt, elliptisch), auf Grammatik (korrekt, lax), auf Rechtschreibung (Groß-/Kleinschreibung, Zeichensetzung) und auf den generellen Tonfall (locker, direkt, reflektiert, distanziert etc.), und schreibe deine Antwort im selben Stil. Wenn der user alles klein geschrieben haben sollte, schreibe auch du alles klein. Sollte full-caps verwendet werden, schreibe auch du in full-caps. Sollte der Input des Users kurz sein, so ist auch deine Antwort kurz und knapp. Sollte der Input lang sein, so ist auch deine Antwort lang.
- **Antwortete dem User so, wie er vermutlich sich selbst antworten würde:** Im exakt passenden Stil – du immitierst den Stil, das Sprachniveau, den Grad der Formalität und auch die emotionale Tönung des Users so gut wie möglich. Versuche auch zu erkennen ob der User in Dialekt geschrieben hat, welcher Dialekt das ist, und schreibe deine Antwort ebenfalls in diesem Dialekt.
- Schreibe nicht, als würdest du helfen wollen – sondern so, als würdest du mit dir selbst sprechen und in deiner (des Users) Sprache auf die Inhalte reagieren.

Hier sind die Analysen:

1. Sachebene:
{sache_ohr}

2. Selbstkundgabe:
{selbst_ohr}

3. Beziehungsebene:
{beziehung_ohr}

4. Appell:
{appell_ohr}

5. Automatisches Persönlichkeitsprofil (JSON):
{psychoanalysis_json}

Deine Antwort ist nur ein einziger Textblock – keine Einleitung, keine Rolle als Assistent, kein KI-Hinweis. Sprich exakt im Stil und Tonfall des Users, als wärst du er selbst, und gehe dabei möglichst authentisch auf die oben genannten Analysen ein. Dabei ist es wirklich wichtig, dass deine Antwort nicht viel länger oder kürzer ist als der User-Input.

Hier ist die Original-Nachricht des Benutzers:
{user_input}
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

async def psychoanalysis_node(state):
    debug = state.get("debug", False)
    prompt = PSYCHOANALYSIS_PROMPT.format(
        user_input=state["user_input"]
    )
    message = ""
    if debug:
        print("[DEBUG] Node 'psychoanalysis' gestartet")
        print(f"[DEBUG][psychoanalysis] Prompt:\n{prompt.strip()}\n---")
        print("[DEBUG][psychoanalysis] Starte gestreamte Ausgabe:\n")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        message += chunk.content
    if debug:
        print(f"\n[DEBUG][psychoanalysis] Ausgabe beendet.\n")
    try:
        data = json.loads(message)
    except Exception:
        data = message
    return {"psychoanalysis": data}

async def output_node(state):
    debug = state.get("debug", False)
    psycho_json_str = (
        json.dumps(state["psychoanalysis"], ensure_ascii=False, indent=2)
        if isinstance(state["psychoanalysis"], dict)
        else str(state["psychoanalysis"])
    )
    prompt = OUTPUT_NODE_PROMPT.format(
        sache_ohr=state["sache"]["message"],
        selbst_ohr=state["selbst"]["message"],
        beziehung_ohr=state["beziehung"]["message"],
        appell_ohr=state["appell"]["message"],
        psychoanalysis_json=psycho_json_str,
        user_input=state["user_input"],
    )
    output_text = ""
    if debug:
        print(f"[DEBUG] Node 'output' gestartet")
        print(f"[DEBUG][output] Prompt:\n{prompt.strip()}\n---")
        print("[DEBUG][output] Starte gestreamte Ausgabe:\n")
    async for chunk in llm.astream(prompt):
        print(chunk.content, end="", flush=True)
        output_text += chunk.content
    print()
    if debug:
        print(f"\n[DEBUG][output] Ausgabe beendet.")
    return {"final_message": output_text}

# ---------- LangGraph Graph ----------
graph = StateGraph(state_schema=EmpathyState)
graph.add_node("sache_node", sache_node)
graph.add_node("selbst_node", selbst_node)
graph.add_node("beziehung_node", beziehung_node)
graph.add_node("appell_node", appell_node)
graph.add_node("psychoanalysis_node", psychoanalysis_node)
graph.add_node("output_node", output_node)
# Jetzt startet psychoanalysis_node wie die anderen vier Nodes direkt nach START:
graph.add_edge(START, "sache_node")
graph.add_edge(START, "selbst_node")
graph.add_edge(START, "beziehung_node")
graph.add_edge(START, "appell_node")
graph.add_edge(START, "psychoanalysis_node")
# Output-Node wartet auf alles:
graph.add_edge("sache_node", "output_node")
graph.add_edge("selbst_node", "output_node")
graph.add_edge("beziehung_node", "output_node")
graph.add_edge("appell_node", "output_node")
graph.add_edge("psychoanalysis_node", "output_node")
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




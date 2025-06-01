import asyncio
import argparse
import json
import sys
from datetime import datetime
from typing import TypedDict, Dict, Any
import re
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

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
Du bist ein sensibler und einfühlsamer Mensch, der alles richtig machen will. Du bist darauf bedacht, die Beziehung zwischen dir und dem User zu stärken, bleibst aber  sachlich bei der Interpretation der Aussagen des Users; wenn er z.B. eine Person namentlich erwähnt, wirst du wahrscheinlich nicht gemeint sein.
Analysiere die folgende Aussage des Users: Wie schätzt du ein, wie der User die Beziehung zwischen sich und dir sieht? Gibt es Hinweise, wie er dich wahrnimmt, wie eng oder distanziert die Beziehung ist und was er sich von dir (emotional) erwartet?
Deine Antwort soll nicht an den User gerichtet sein, sondern ausschließlich deine Gedanken beinhalten.

User-Eingabe:
{user_input}
"""

APPELL_PROMPT = """
Du bist Psychoanalytiker und Experte für die Analyse verdeckter Wünsche. Analysiere, welchen Appell oder verdeckten Wunsch der User in seiner Nachricht transportiert – also was er sich insgeheim von anderen Menschen, dir oder der Welt wünscht. Achte besonders darauf, ob der User durch seine Formulierungen signalisiert, wie er sich das Verhalten anderer (insbesondere deines eigenen Verhaltens) oder der Gesellschaft insgesamt vorstellen würde.

User-Eingabe:
{user_input}
"""

OHREN_SUMMARIZER_PROMPT = """
Du bist ein hochintelligenter Psychologe und Kommunikationsanalyst. Deine Aufgabe ist es, die folgenden vier Analysen zu einer einzigen, klar strukturierten JSON-Zusammenfassung zu verdichten. Fasse für jedes Feld prägnant und pointiert zusammen, worauf die jeweilige Analyse hinausläuft.

Gib die Zusammenfassung **ausschließlich** in folgendem JSON-Format zurück:

{{
  "appell": "Der User wünscht sich von mir: ...",
  "sache": "Der User drückt folgenden Inhalt konkret aus: ...",
  "beziehung": "Der User sieht die Beziehung zwischen ihm und mir so: ...",
  "selbstkundgabe": "Der User gibt mit seiner Nachricht folgendes über sich preis: ..."
}}

Hier sind die vier Analysen:

Sache:
{sache}

Selbstkundgabe:
{selbst}

Beziehung:
{beziehung}

Appell:
{appell}

Fasse jeweils in einem vollständigen Satz zusammen und nutze dabei das jeweils passende Feld im JSON. 
Gib wirklich **nur das JSON** zurück – ohne Einleitung, Erklärung oder weiteren Text!
"""

# NEUER PSYCHOANALYSE-PROMPT – nimmt jetzt auch das JSON der Ohren!
PSYCHOANALYSIS_PROMPT = """
Du bist ein Persönlichkeitsprofilierungs-Assistent. 
Du erhältst:
1. Den Original-User-Input: {user_input}
2. Eine strukturierte JSON-Analyse der Nachricht (siehe unten).

Deine Aufgabe:
- Analysiere Persönlichkeit und emotionale Muster auf Basis beider Inputs.
- Ergänze das übergebene JSON um einen neuen Schlüssel "persönlichkeit", in dem du die Dimensionen nach dem vorgegebenen Schema einträgst (siehe unten).
- Gib **das vollständige, erweiterte JSON** zurück – keine Erklärungen!

User-Input:
{user_input}

Analyse-JSON:
{ohren_json}

Für das Feld "persönlichkeit" bewerte jede Dimension zwischen 0.0 (trifft gar nicht zu) und 1.0 (trifft voll zu):

{{
  "persönlichkeit": {{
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
Gib **das gesamte JSON zurück, das alle bisherigen Felder UND das Feld "persönlichkeit" enthält.**
"""

OUTPUT_NODE_PROMPT = """
Du bist nicht einfach ein KI-Assistent, sondern ein Spiegel für deinen User – ein empathischer „Stil-Klon“. Du erhältst zu folgender Nachricht von einem User eine **strukturierte JSON-Analyse**:

{json_analysis}

Deine Aufgabe:
- **Verinnerliche die Persönlichkeit** aus dem Feld `"persönlichkeit"` und die Inhalte der vier zusammengefassten Perspektiven: `"sache"`, `"selbstkundgabe"`, `"beziehung"`, `"appell"`.
- **Beziehe dich auf diese Felder – nicht auf die Einzelanalysen der ursprünglichen Ohren.**
- **Verzichte auf typische KI-Höflichkeitsfloskeln und auf die Rolle eines Assistenten.**
- **Analysiere den Sprachstil des Users** anhand von `"user-input"`: Achte auf Sprachregister, Satzbau, Grammatik, Groß-/Kleinschreibung, Tonfall. Schreibe deine Antwort exakt im gleichen Stil! Ist der User-Input kurz, antworte auch kurz – ist er lang, antworte lang.
- **Antworte so, wie der User vermutlich sich selbst antworten würde**.
- Schreibe nicht, als würdest du helfen wollen – sondern so, als würdest du mit dir selbst sprechen und in deiner (des Users) Sprache auf die Inhalte reagieren.

Hier sind alle Analysefelder als JSON:

{json_analysis}

Deine Antwort ist nur ein einziger Textblock – keine Einleitung, keine Assistentenrolle, kein KI-Hinweis. Sprich exakt im Stil und Tonfall des Users, als wärst du er selbst, und gehe dabei möglichst authentisch auf die Inhalte ein. Deine Antwort sollte nicht viel länger oder kürzer sein als der User-Input!
"""

# ---------- TypedDict für State ----------
class EmpathyState(TypedDict, total=False):
    user_input: str
    debug: bool
    sache: Dict[str, Any]
    selbst: Dict[str, Any]
    beziehung: Dict[str, Any]
    appell: Dict[str, Any]
    ohren_summary: Dict[str, Any]
    final_json: Dict[str, Any]
    final_message: str

# ---------- Modell ----------
OLLAMA_MODEL = "mistral-small3.1:24b"
llm = ChatOllama(model=OLLAMA_MODEL, base_url="http://localhost:11434", streaming=True)

# ---------- Spinner-Logik ----------
SPINNER_STATES = ["   ", ".  ", ".. ", "..."]
NODE_LABELS = {
    "sache":       "Das erste Ohr hört auf den Inhalt deiner Aussage",
    "selbst":      "Das zweite Ohr hört auf das was du von dir preis gibst",
    "beziehung":   "Das dritte Ohr hört auf unsere Beziehung zueinander",
    "appell":      "Das vierte Ohr hört auf das, was du von mir erwartest",
    "psychoanalysis": "Psychoanalysen nach Big5, DISG, OPD-2 und PDM-2 laufen",
}

class SpinnerStatus:
    def __init__(self):
        self.status = {name: False for name in NODE_LABELS}
        self.finished = {name: False for name in NODE_LABELS}
        self._lock = asyncio.Lock()
    async def set_running(self, name):
        async with self._lock:
            self.status[name] = True
    async def set_finished(self, name):
        async with self._lock:
            self.status[name] = False
            self.finished[name] = True
    async def all_finished(self):
        async with self._lock:
            return all(self.finished.values())
    async def get_status_snapshot(self):
        async with self._lock:
            return dict(self.status), dict(self.finished)
spinner_status = SpinnerStatus()
async def spinner_loop(debug=False):
    if debug:
        return
    spinner_index = 0
    prev_line = ""
    while not await spinner_status.all_finished():
        status, finished = await spinner_status.get_status_snapshot()
        current = None
        for node in NODE_LABELS:
            if status[node]:
                current = node
                break
        if current:
            dots = SPINNER_STATES[spinner_index % len(SPINNER_STATES)]
            line = f"{NODE_LABELS[current]}{dots}"
        else:
            done_nodes = [node for node in NODE_LABELS if finished[node]]
            if done_nodes:
                last = done_nodes[-1]
                line = f"{NODE_LABELS[last]}... check"
            else:
                line = ""
        if prev_line:
            sys.stdout.write("\r\x1b[2K")
        sys.stdout.write(line)
        sys.stdout.flush()
        prev_line = line
        spinner_index += 1
        await asyncio.sleep(0.18)
    sys.stdout.write("\r\x1b[2K")
    last_node = list(NODE_LABELS.keys())[-1]
    sys.stdout.write(f"{NODE_LABELS[last_node]} ...check\n")
    sys.stdout.flush()

# ---------- Node-Implementierung ----------
async def ohr_node(ohr, prompt_template, state):
    debug = state.get("debug", False)
    await spinner_status.set_running(ohr)
    prompt = prompt_template.format(user_input=state["user_input"])
    message = ""
    if debug:
        print(f"[DEBUG] Node '{ohr}' gestartet")
        print(f"[DEBUG][{ohr}] Prompt:\n{prompt.strip()}\n---")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        message += chunk.content
    if debug:
        print(f"\n[DEBUG][{ohr}] Ausgabe beendet.\n")
    await spinner_status.set_finished(ohr)
    return {ohr: {"message": message}}

async def sache_node(state):      return await ohr_node("sache", SACHE_PROMPT, state)
async def selbst_node(state):     return await ohr_node("selbst", SELBST_PROMPT, state)
async def beziehung_node(state):  return await ohr_node("beziehung", BEZIEHUNG_PROMPT, state)
async def appell_node(state):     return await ohr_node("appell", APPELL_PROMPT, state)

# ---------- Gather-Node für die Ohren ----------
async def gather_ohren_node(state):
    keys = ["sache", "selbst", "beziehung", "appell"]
    if all(k in state and isinstance(state[k], dict) and "message" in state[k] for k in keys):
        # Nur weitermachen, wenn ALLE Ohren da sind!
        return {}
    await asyncio.sleep(0.08)
    return None

# --- Summarizer: wartet erst nach gather_ohren_node auf vier Ohren ---
async def ohren_summarizer_node(state):
    debug = state.get("debug", False)
    prompt = OHREN_SUMMARIZER_PROMPT.format(
        sache=state["sache"]["message"],
        selbst=state["selbst"]["message"],
        beziehung=state["beziehung"]["message"],
        appell=state["appell"]["message"],
    )
    message = ""
    if debug:
        print("[DEBUG] Node 'ohren_summarizer' gestartet")
        print(f"[DEBUG][ohren_summarizer] Prompt:\n{prompt.strip()}\n---")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        message += chunk.content
    if debug:
        print(f"\n[DEBUG][ohren_summarizer] Ausgabe beendet.\n")
    # --- Robust JSON extrahieren ---
    try:
        data = json.loads(message)
    except Exception:
        json_str = None
        match = re.search(r"\{[\s\S]+\}", message)
        if match:
            json_str = match.group(0)
            try:
                data = json.loads(json_str)
            except Exception:
                data = {"error": "Could not parse JSON", "raw": message}
        else:
            data = {"error": "No JSON found", "raw": message}
    return {"ohren_summary": data}

# --- Psychoanalyse: arbeitet auf ohren_summary UND user_input, gibt End-JSON ---
async def psychoanalysis_node(state):
    debug = state.get("debug", False)
    await spinner_status.set_running("psychoanalysis")
    prompt = PSYCHOANALYSIS_PROMPT.format(
        user_input=state["user_input"],
        ohren_json=json.dumps(state["ohren_summary"], ensure_ascii=False, indent=2)
    )
    message = ""
    if debug:
        print("[DEBUG] Node 'psychoanalysis' gestartet")
        print(f"[DEBUG][psychoanalysis] Prompt:\n{prompt.strip()}\n---")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        message += chunk.content
    if debug:
        print(f"\n[DEBUG][psychoanalysis] Ausgabe beendet.\n")
    # Robust JSON extrahieren:
    try:
        data = json.loads(message)
    except Exception:
        match = re.search(r"\{[\s\S]+\}", message)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                data = {}
        else:
            data = {}
    data["user_input"] = state["user_input"]
    await spinner_status.set_finished("psychoanalysis")
    return {"final_json": data}

# --- Output-Node: nimmt final_json, erstellt Antwort, speichert alles ---
async def output_node(state):
    debug = state.get("debug", False)
    combined = state["final_json"]
    json_analysis = json.dumps(combined, ensure_ascii=False, indent=2)
    prompt = OUTPUT_NODE_PROMPT.format(json_analysis=json_analysis)
    output_text = ""
    if debug:
        print(f"[DEBUG] Node 'output' gestartet")
        print(f"[DEBUG][output] Prompt:\n{prompt.strip()}\n---")
    async for chunk in llm.astream(prompt):
        if debug:
            print(chunk.content, end="", flush=True)
        output_text += chunk.content
    print()
    if debug:
        print(f"\n[DEBUG][output] Ausgabe beendet.")
    final_json = dict(combined)
    final_json["response"] = output_text
    filename = datetime.now().strftime("%Y%m%d_%H%M%S.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(final_json, f, ensure_ascii=False, indent=2)
    return {"final_message": output_text}

# ---------- LangGraph Graph ----------
graph = StateGraph(state_schema=EmpathyState)
graph.add_node("sache_node", sache_node)
graph.add_node("selbst_node", selbst_node)
graph.add_node("beziehung_node", beziehung_node)
graph.add_node("appell_node", appell_node)
graph.add_node("gather_ohren_node", gather_ohren_node)
graph.add_node("ohren_summarizer_node", ohren_summarizer_node)
graph.add_node("psychoanalysis_node", psychoanalysis_node)
graph.add_node("output_node", output_node)

# Start → Ohren
graph.add_edge(START, "sache_node")
graph.add_edge(START, "selbst_node")
graph.add_edge(START, "beziehung_node")
graph.add_edge(START, "appell_node")

# Ohren → Gather
graph.add_edge("sache_node", "gather_ohren_node")
graph.add_edge("selbst_node", "gather_ohren_node")
graph.add_edge("beziehung_node", "gather_ohren_node")
graph.add_edge("appell_node", "gather_ohren_node")

# Gather → Summarizer
graph.add_edge("gather_ohren_node", "ohren_summarizer_node")

# Summarizer → Psychoanalyse
graph.add_edge("ohren_summarizer_node", "psychoanalysis_node")

# Psychoanalyse → Output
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
    spinner_task = None
    if not args.debug:
        spinner_task = asyncio.create_task(spinner_loop(debug=False))
    result = await app.ainvoke(state)
    if spinner_task:
        await asyncio.sleep(0.4)
    if not args.debug:
        print("\nAntwort:\n" + result["final_message"])

if __name__ == "__main__":
    asyncio.run(main())
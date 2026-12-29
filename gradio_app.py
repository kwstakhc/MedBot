import gradio as gr
import pandas as pd
import copy
import json
import os
import time
from src.anonymize_log import redact_patient_info

from src.world import setup_initial_world
from src.context import DialogueContext
from src.unified_resolver import UnifiedResolver
from src.agent import HospitalAgent
from src.persistence import SQLiteStore
from src.single_llm_agent import SingleLLMAgent

# Initialize Global State
print("Initializing MedBot hospital microworld...")
world = setup_initial_world()
store = SQLiteStore(os.environ.get("MEDBOT_DB_PATH", "data/medbot.sqlite3"))
store.load_world(world)
store.clear_history()
agent_engine = HospitalAgent(store=store)
resolver = UnifiedResolver(world)
single_llm_agent = SingleLLMAgent()
context = DialogueContext()
history_stack = []

def generate_dashboard():
    data = []
    for o_id, obj in world.objects.items():
        for b in obj.batches:
            if b.quantity > 0:
                alert = "OK"
                if b.expiry_date.timestamp() < __import__('datetime').datetime.now().timestamp():
                    alert = "EXPIRED"
                elif obj.total_quantity < obj.par_level:
                    alert = "LOW STOCK"
                
                data.append({
                    "Name": obj.name,
                    "Category": obj.category,
                    "Zone": b.zone,
                    "Quantity": b.quantity,
                    "Expiry": b.expiry_date.strftime("%Y-%m-%d"),
                    "Alert": alert
                })
    df = pd.DataFrame(data).rename(columns={
        "Name": "Αντικείμενο", "Category": "Κατηγορία", "Zone": "Τοποθεσία",
        "Quantity": "Ποσότητα", "Expiry": "Λήξη", "Alert": "Ένδειξη",
    }) if data else pd.DataFrame(columns=["Αντικείμενο", "Κατηγορία", "Τοποθεσία", "Ποσότητα", "Λήξη", "Ένδειξη"])
    return df

def get_audit_log():
    try:
        with open("audit.log", "r", encoding="utf-8") as f:
            lines = f.readlines()
            return "".join(lines[-20:])
    except:
        return "Δεν υπάρχουν ακόμη εγγραφές ελέγχου."

def process_command(user_msg, chat_history, role, zone, auth_toggle, nlu_mode="Single LLM Agent"):
    global world, history_stack
    
    if not user_msg: return "", chat_history, "Δεν δόθηκε εντολή", generate_dashboard(), get_audit_log()
    
    world.agents["user"].role = role
    world.agents["user"].location = zone
    
    # Save state for undo
    history_stack.append((copy.deepcopy(world), copy.deepcopy(context)))
    if len(history_stack) > 10: history_stack.pop(0)
    
    started = time.perf_counter()
    llm_metadata = None
    if nlu_mode == "Single LLM Agent":
        llm_metadata = single_llm_agent.plan_and_execute(
            user_msg, world, context, agent_engine, authorization=auth_toggle
        )
        results = []
        for step in llm_metadata.get("steps", []):
            spec = agent_engine.registry.get(step["tool"])
            results.append({
                "layer": "Single LLM Agent",
                "confidence": 0.0,
                "parsed_command": {"tool": step["tool"], "parameters": step["params"]},
                "action_req": {"tool": step["tool"], **step["params"]},
                "intent": spec.intent if spec else None,
                "condition": step.get("condition"),
            })
        executed = llm_metadata["results"]
        if not results:
            results = [{"layer": "Single LLM Agent", "confidence": 0.0,
                        "parsed_command": {"clarification_required": True}, "action_req": {}}]
    else:
        results = resolver.resolve_command(user_msg, context, nlu_mode=nlu_mode)
        executed = agent_engine.execute_resolved(results, world, context, authorization=auth_toggle)

    responses = []
    debug_traces = []
    if llm_metadata:
        debug_traces.append(f"Αρχιτεκτονική: {llm_metadata['architecture']}")
        debug_traces.append(f"Μοντέλο: {llm_metadata['model']} | Κλήσεις LLM: {llm_metadata['llm_calls']}")
        for attempt in llm_metadata.get("attempts", []):
            outcome = attempt.get("error") or f"απάντησε {attempt['responded']}"
            debug_traces.append(f"Κλήση {attempt['model']} → {outcome}")
        if llm_metadata.get("llm_latency_ms") is not None:
            debug_traces.append(f"Χρόνος LLM: {llm_metadata['llm_latency_ms']:.2f} ms")
        debug_traces.append("Εργαλεία που δόθηκαν στο μοντέλο: " + ", ".join(llm_metadata.get("provided_tools", [])))
        if llm_metadata.get("llm_error"):
            debug_traces.append(f"Αποτυχία μοντέλου: {llm_metadata['llm_error']}")
        if llm_metadata.get("raw_model_output"):
            debug_traces.append("Ακατέργαστη έξοδος μοντέλου (redacted): "
                                + llm_metadata["raw_model_output"])
        elif llm_metadata.get("validation_error"):
            debug_traces.append(f"Αποτυχία επικύρωσης: {llm_metadata['validation_error']}")
        for note in llm_metadata.get("normalization_notes", []):
            debug_traces.append("Ορατή ντετερμινιστική κανονικοποίηση: " + note)
        if llm_metadata.get("raw_plan") is not None:
            debug_traces.append("Αρχική πρόταση LLM (για αξιολόγηση): " + json.dumps(
                llm_metadata["raw_plan"], ensure_ascii=False
            ))
        debug_traces.append("Σχέδιο μετά τις κανονικοποιήσεις (εκτελείται μόνο αν περάσει η επικύρωση): " + json.dumps(
            llm_metadata.get("plan", llm_metadata.get("steps", [])), ensure_ascii=False
        ))
        if llm_metadata.get("preflight_status"):
            debug_traces.append("Ασφαλής προέλεγχος σε απομονωμένο αντίγραφο: "
                                + llm_metadata["preflight_status"])
            for checked in llm_metadata.get("preflight_trace", []):
                checked_tool = checked.get("tool", "χωρίς εργαλείο")
                checked_status = checked.get("status", "άγνωστο")
                debug_traces.append(f"  -> Προέλεγχος {checked_tool}: {checked_status}")
                for line in checked.get("trace", []):
                    debug_traces.append(f"     {line}")
    for index, (res, plan_res) in enumerate(zip(results, executed), start=1):
        debug_traces.append(f"--- Atomic Action ---\nDecomposer Output: {res.get('raw_atomic', {})}")
        debug_traces.append(f"Επιλεγμένη προσέγγιση NLU: {nlu_mode}")
        debug_traces.append(f"NLU routing: {res.get('layer', nlu_mode)}")
        if nlu_mode != "Single LLM Agent":
            debug_traces.append(f"Rule/Hybrid heuristic score (not calibrated): {res.get('confidence', 0.0):.2f}")
        debug_traces.append("Parsed JSON: " + json.dumps(res.get("parsed_command", {}), ensure_ascii=False))
        debug_traces.append(f"NLU latency: {res.get('latency_ms', 0):.2f} ms")
        if res.get("llm_fallback_error"):
            debug_traces.append(f"Η εναλλακτική τοπική NLU απέτυχε ({res['llm_fallback_error']})· συνεχίστηκε με τους κανόνες.")
        req = res.get("action_req") or {}
        if req.get("action"):
            try:
                selected_tool = agent_engine.registry.select(req["action"]).name
            except KeyError:
                selected_tool = "Δεν βρέθηκε καταχωρημένο εργαλείο"
            debug_traces.append(f"Σχέδιο βήματος {index}: {selected_tool} με {json.dumps(req, ensure_ascii=False)}")
        if res.get("condition"):
            debug_traces.append("Συνθήκη σχεδίου: " + json.dumps(res["condition"], ensure_ascii=False))

        status = plan_res["status"]
        debug_traces.append(f"Planner validation: {status}")
        for planner_line in plan_res.get("planner_trace", []):
            debug_traces.append("  -> " + planner_line)
        if plan_res.get("tool"):
            debug_traces.append(f"Εργαλείο: {plan_res['tool']} | Παράμετροι: {json.dumps(plan_res.get('parameters', {}), ensure_ascii=False)}")

        icon = "✅" if status == "success" else "⚠️" if status == "auth_required" else "❌"
        if status == "skipped":
            icon = "⏭️"
        msg = plan_res.get("user_message") or (plan_res["trace"][0] if plan_res.get("trace") else "Η ενέργεια ολοκληρώθηκε.")
        responses.append(f"{icon} {msg}")
        
        for t in plan_res["trace"]:
            debug_traces.append(f"  -> {t}")
            
    debug_traces.append(f"Total latency: {(time.perf_counter()-started)*1000:.2f} ms")
    bot_reply = "\n\n".join(responses)
    chat_history.append({"role": "user", "content": redact_patient_info(user_msg)})
    chat_history.append({"role": "assistant", "content": bot_reply})
    
    return "", chat_history, "\n".join(debug_traces), generate_dashboard(), get_audit_log()

def undo_last(chat_history):
    global world, context, history_stack
    if not history_stack:
        return chat_history, "Δεν υπάρχει προηγούμενη ενέργεια για αναίρεση.", generate_dashboard()
    world, context = history_stack.pop()
    resolver.world = world
    store.save_world(world)
    chat_history.append({"role": "user", "content": "Αναίρεση"})
    chat_history.append({"role": "assistant", "content": "✅ Η προηγούμενη ενέργεια αναιρέθηκε."})
    return chat_history, "Η προηγούμενη ενέργεια αναιρέθηκε.", generate_dashboard()

def build_demo():
    """Create the web layout only when launching; callbacks can be tested offline."""
    with gr.Blocks() as demo:
        gr.Markdown("# 🏥 MedBot — Ευφυής βοηθός νοσοκομειακού αποθέματος")

        with gr.Row():
            with gr.Column(scale=1):
                role_dd = gr.Dropdown(choices=["nurse", "pharmacist", "doctor"], value="nurse", label="Ρόλος χρήστη (προσομοίωση)")
                zone_dd = gr.Dropdown(choices=["Φαρμακείο", "ΜΕΘ", "Αποθήκη", "Θάλαμος"], value="Φαρμακείο", label="Τρέχουσα τοποθεσία")
                nlu_mode = gr.Dropdown(choices=["Rule-based", "Hybrid (Gemini cloud)", "Single LLM Agent"], value="Single LLM Agent", label="NLU approach (LLM modes use Gemini cloud)")
                auth_toggle = gr.Checkbox(label="Προσομοίωση πρόσθετης εξουσιοδότησης", value=False)
                undo_btn = gr.Button("⏪ Αναίρεση τελευταίας ενέργειας")

            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("💬 Συνομιλία"):
                        chatbot = gr.Chatbot(height=500)
                        with gr.Row():
                            msg = gr.Textbox(placeholder="π.χ. Έλεγξε αν υπάρχουν 10 σύριγγες 5ml και, αν υπάρχουν, φέρε μου 3", show_label=False, scale=4)
                            submit_btn = gr.Button("Αποστολή", variant="primary", scale=1)

                        with gr.Accordion("🔍 Σχέδιο και ίχνος εκτέλεσης", open=False):
                            trace_box = gr.Textbox(lines=10, interactive=False, label="Ανάλυση, επιλογή εργαλείων και έλεγχοι")

                    with gr.Tab("📊 Απόθεμα"):
                        inventory_df = gr.Dataframe(value=generate_dashboard(), interactive=False)
                        gr.Markdown("### Πρόσφατες εγγραφές ελέγχου")
                        audit_box = gr.Textbox(lines=10, interactive=False, value=get_audit_log())

        submit_btn.click(process_command, [msg, chatbot, role_dd, zone_dd, auth_toggle, nlu_mode], [msg, chatbot, trace_box, inventory_df, audit_box])
        msg.submit(process_command, [msg, chatbot, role_dd, zone_dd, auth_toggle, nlu_mode], [msg, chatbot, trace_box, inventory_df, audit_box])
        undo_btn.click(undo_last, [chatbot], [chatbot, trace_box, inventory_df])
    return demo


if __name__ == "__main__":
    build_demo().launch(theme=gr.themes.Soft())

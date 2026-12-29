from src.world import WorldState, MedicalObject, ActionType, Batch
from src.context import DialogueContext
from datetime import datetime, timedelta

class SafetyError(Exception): pass
class PlanError(Exception): pass
class AuthRequired(Exception): pass

def get_available_batches(obj: MedicalObject, exclude_expired: bool = False, excluded_size: str = None, preferred_zone: str = None):
    now = datetime.now()
    batches = obj.batches
    
    if exclude_expired:
        batches = [b for b in batches if b.expiry_date > now]
        
    if excluded_size and obj.size and excluded_size in obj.size:
        batches = [] # If object itself is excluded by size, no batches available
        
    # Sort by preferred_zone first, then by expiry date (FIFO)
    def sort_key(b):
        return (0 if b.zone == preferred_zone else 1, b.expiry_date)
        
    batches = sorted(batches, key=sort_key)
    return batches

def plan_and_execute(action_req: dict, world: WorldState, context: DialogueContext) -> dict:
    intent = action_req.get("action")
    obj_id = action_req.get("object_id")
    qty = action_req.get("quantity")
    if qty is None:
        if intent in ("FETCH", "GIVE", "PLACE"):
            message = "Ποια ποσότητα θέλετε; Χρειάζεται διευκρίνιση."
            return {"status": "clarification_required", "trace": [message],
                    "user_message": message, "color": "yellow"}
        qty = 1.0
        
    fallback_id = action_req.get("fallback_object_id")
    exclude_expired = action_req.get("exclude_expired", False)
    auth_provided = action_req.get("auth_provided", False)
    assumed_quantity_msg = action_req.get("assumed_quantity_msg")
    
    excluded_state = action_req.get("excluded_state")
    if excluded_state == "ληγμένο":
        exclude_expired = True
    excluded_size = action_req.get("excluded_size")
    
    agent = world.agents.get("user")
    # Validate before any mutation; synthetic demo interactions are not medical guidance.
    if intent in ("FETCH", "GIVE") and obj_id in world.objects:
        obj_check = world.objects[obj_id]
        if obj_check.is_controlled and (agent is None or agent.role not in ("doctor", "pharmacist")):
            return {"status":"blocked", "trace":["Απαγορεύεται η διαχείριση ελεγχόμενης ουσίας για αυτόν τον ρόλο."], "color":"red"}
        if intent == "GIVE" and obj_check.category == "Φάρμακα":
            active = set(action_req.get("concomitant_medications") or [])
            if active.intersection(world.interactions.get(obj_id, set())):
                return {"status":"blocked", "trace":["ΚΛΙΝΙΚΗ ΠΡΟΕΙΔΟΠΟΙΗΣΗ: Εντοπίστηκε σύγκρουση στον δοκιμαστικό πίνακα αλληλεπιδράσεων. Η ενέργεια αποκλείστηκε."], "color":"red"}
        if intent == "GIVE" and obj_check.is_controlled and not auth_provided:
            return {"status":"auth_required", "trace":["Απαιτείται πρόσθετη εξουσιοδότηση για ελεγχόμενη ουσία."], "color":"yellow"}

    
    trace = []
    
    if assumed_quantity_msg:
        trace.append(f"({assumed_quantity_msg})")
        
    if qty == 0:
        trace.append("Quantity 0 requested. Action aborted.")
        return {"status": "success", "trace": trace, "color": "yellow"}
    
    if intent == "CHECK_STOCK":
        object_ids = action_req.get("object_ids") or ([obj_id] if obj_id else [])
        if not object_ids: return {"status": "error", "trace": ["No object specified for check stock."]}
        objects = [world.objects[object_id] for object_id in object_ids]
        requested_zone = action_req.get("location")
        total = sum(obj.get_quantity_in_zone(requested_zone) if requested_zone else obj.total_quantity
                    for obj in objects)
        display_name = objects[0].name if all(obj.name == objects[0].name for obj in objects) else ", ".join(obj.name for obj in objects)
        zone_label = f" in {requested_zone}" if requested_zone else " overall"
        trace.append(f"Checked stock for {display_name}. Total{zone_label}: {total}.")

        zones_stock = {}
        for obj in objects:
            for b in obj.batches:
                if not requested_zone or b.zone == requested_zone:
                    zones_stock[b.zone] = zones_stock.get(b.zone, 0) + b.quantity
            
        for z, count in zones_stock.items():
            if count > 0:
                trace.append(f"- In {z}: {count}")
                
        par_level = sum(obj.par_level for obj in objects)
        if total < par_level:
            trace.append(f"WARNING: Stock is below par level ({total} < {par_level})")
        context.update(intent, object_ids)
        data = {"name": display_name, "quantity": total, "zones": zones_stock}
        if len(object_ids) == 1:
            data["object_id"] = object_ids[0]
        else:
            data["object_ids"] = list(object_ids)
        return {"status": "success", "trace": trace, "color": "green",
                "data": data,
                "user_message": f"Υπάρχουν συνολικά {total} τεμ. από {display_name}{' στο ' + requested_zone if requested_zone else ''}."}
        
    if intent == "LOCATE":
        if not obj_id: return {"status": "error", "trace": ["No object specified to locate."]}
        obj = world.objects[obj_id]
        zones = set(b.zone for b in obj.batches if b.quantity > 0)
        if zones:
            trace.append(f"Found {obj.name} in zones: {', '.join(zones)}")
        else:
            trace.append(f"{obj.name} is not found anywhere.")
        context.update(intent, [obj_id])
        return {"status": "success", "trace": trace, "color": "green",
                "data": {"object_id": obj_id, "name": obj.name, "zones": sorted(zones)},
                "user_message": (f"Το αντικείμενο «{obj.name}» βρίσκεται στα σημεία: {', '.join(sorted(zones))}."
                                 if zones else f"Δεν βρέθηκε διαθέσιμο απόθεμα για το αντικείμενο «{obj.name}».")}
        
    if intent == "GIVE":
        if not obj_id: return {"status": "error", "trace": ["No object specified."]}
        obj = world.objects[obj_id]
        display_qty = int(qty) if float(qty).is_integer() else qty
        held = agent.holding.get(obj_id, 0)
        if held < qty:
            trace.append(f"Failed: You cannot give {display_qty}x {obj.name} because you are only holding {held}.")
            return {"status": "blocked", "trace": trace, "color": "red",
                    "user_message": f"Δεν μπορείτε να παραδώσετε {display_qty} τεμ. {obj.name}, επειδή κρατάτε μόνο {held}."}
        agent.holding[obj_id] -= qty
        trace.append(f"GIVE {display_qty}x {obj.name}")
        context.update(intent, [obj_id])
        return {"status": "success", "trace": trace, "color": "green",
                "data": {"object_id": obj_id, "name": obj.name, "quantity": qty},
                "user_message": f"Παραδόθηκαν {display_qty} τεμ. {obj.name}."}

    if intent == "FETCH":
        if not obj_id: return {"status": "error", "trace": ["No object specified."]}
        obj = world.objects[obj_id]
        display_qty = int(qty) if float(qty).is_integer() else qty
        if obj.is_controlled and not auth_provided:
            return {"status": "auth_required", "trace": [f"Authorization required to fetch {obj.name} (Controlled Substance)"],
                    "color": "yellow", "user_message": "Απαιτείται πρόσθετη εξουσιοδότηση για ελεγχόμενη ουσία."}

        batches = get_available_batches(obj, exclude_expired, excluded_size, agent.location)
        total_avail = sum(b.quantity for b in batches)
        if total_avail < qty:
            if fallback_id:
                trace.append(f"Insufficient stock for {obj.name}. Trying substitute...")
                return plan_and_execute({**action_req, "object_id": fallback_id, "fallback_object_id": None, "is_substitution": True}, world, context)
            trace.append(f"Failed: Insufficient stock for {obj.name}. Need {qty}, have {total_avail}.")
            return {"status": "blocked", "trace": trace, "color": "red",
                    "user_message": f"Δεν υπάρχει επαρκές απόθεμα για {obj.name}: ζητήθηκαν {display_qty}, διαθέσιμα {total_avail}."}

        remaining = qty
        used_batches = []
        for batch in batches:
            if remaining <= 0:
                break
            if batch.quantity > 0:
                take = min(batch.quantity, remaining)
                batch.quantity -= take
                remaining -= take
                used_batches.append((batch.batch_id, take))

        context.update(intent, [obj_id])
        agent.holding[obj_id] = agent.holding.get(obj_id, 0) + qty
        trace.append(f"{intent} {display_qty}x {obj.name}")
        for batch_id, amount in used_batches:
            display_amount = int(amount) if float(amount).is_integer() else amount
            trace.append(f"- Allocated {display_amount} from batch {batch_id}")
        if obj.total_quantity < obj.par_level:
            trace.append(f"WARNING: {obj.name} stock dropped below par level ({obj.total_quantity} < {obj.par_level})")
        color = "green"
        if action_req.get("is_substitution"):
            trace.insert(0, f"SIMULATED SUGGESTION: Using {obj.name} as substitute. Clinician approval required in real world.")
            color = "yellow"
        return {"status": "success", "trace": trace, "color": color,
                "data": {"object_id": obj_id, "name": obj.name, "quantity": int(qty),
                         "remaining_stock": obj.total_quantity,
                         "allocations": [{"batch_id": batch_id, "quantity": int(amount)}
                                         for batch_id, amount in used_batches]},
                "user_message": f"Μεταφέρθηκαν {display_qty} τεμ. {obj.name} σε εσάς."}

    if intent == "PLACE":
        if not obj_id: return {"status": "error", "trace": ["No object specified."]}
        obj = world.objects[obj_id]
        held = agent.holding.get(obj_id, 0)
        display_qty = int(qty) if float(qty).is_integer() else qty
        if held < qty:
            trace.append(f"Failed: You are holding {held}x {obj.name}, not {display_qty}.")
            return {"status": "blocked", "trace": trace, "color": "red",
                    "user_message": f"Δεν κρατάτε {display_qty} τεμ. {obj.name} για να τα τοποθετήσετε."}
        batch = next((b for b in obj.batches if b.zone == agent.location), None)
        if batch is None:
            batch = Batch(f"RET-{obj.id}-{len(obj.batches) + 1}", 0,
                          datetime.now() + timedelta(days=365), agent.location)
            obj.batches.append(batch)
        batch.quantity += int(qty)
        agent.holding[obj_id] -= int(qty)
        context.update(intent, [obj_id], zone=agent.location)
        trace.append(f"PLACE {display_qty}x {obj.name} at {agent.location}")
        return {"status": "success", "trace": trace, "color": "green",
                "data": {"object_id": obj_id, "name": obj.name, "quantity": int(qty), "zone": agent.location},
                "user_message": f"Τοποθετήθηκαν {display_qty} τεμ. {obj.name} στο σημείο {agent.location}."}
        
    if intent == "INSPECT":
        obj = world.objects[obj_id]
        trace.append(f"INSPECTED {obj.name}. Stock: {obj.total_quantity}. Expiry: {[b.expiry_date.strftime('%Y-%m-%d') for b in obj.batches if b.quantity > 0]}")
        context.update(intent, [obj_id])
        return {"status": "success", "trace": trace, "color": "green",
                "data": {"object_id": obj_id, "name": obj.name, "quantity": obj.total_quantity,
                         "expiry_dates": [b.expiry_date.isoformat() for b in obj.batches if b.quantity > 0]},
                "user_message": f"Έλεγχος {obj.name}: απόθεμα {obj.total_quantity} τεμ."}
        
    if intent == "OPEN" or intent == "CLOSE":
        obj = world.objects[obj_id]
        if not obj.is_container:
            return {"status": "blocked", "trace": [f"Cannot {intent} {obj.name}, it is not a container."], "color": "red"}
        obj.is_open = (intent == "OPEN")
        trace.append(f"{intent}ED {obj.name}")
        context.update(intent, [obj_id])
        verb = "Ανοίχτηκε" if intent == "OPEN" else "Κλείστηκε"
        return {"status": "success", "trace": trace, "color": "green",
                "data": {"object_id": obj_id, "name": obj.name, "is_open": obj.is_open},
                "user_message": f"{verb} το {obj.name}."}

    return {"status": "error", "trace": [f"Unknown action: {intent}"], "color": "red"}

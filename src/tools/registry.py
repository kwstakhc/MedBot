"""Explicit tool catalog. LLMs may propose calls; only validated tools execute."""
from dataclasses import dataclass
from typing import Callable
from src.planner import plan_and_execute

INTENT_TO_TOOL = {
    'FETCH':'inventory.fetch', 'GIVE':'inventory.give',
    'CHECK_STOCK':'inventory.check_stock', 'LOCATE':'inventory.locate',
    'INSPECT':'inventory.inspect', 'PLACE':'inventory.place',
    'OPEN':'inventory.open', 'CLOSE':'inventory.close',
}

@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    intent: str
    mutates: bool
    required: tuple = ()
    result_fields: tuple = ()

    def schema(self):
        props = {'object_id': {'type':'string'}, 'object_ids': {'type':'array','items':{'type':'string'}},
                 'location': {'type':'string'}, 'quantity': {'type':'integer','minimum':1},
                 'auth_provided': {'type':'boolean'}, 'fallback_object_id': {'type':'string'}, 'exclude_expired': {'type':'boolean'}, 'excluded_size': {'type':'string'}, 'excluded_state': {'type':'string'}, 'assumed_quantity_msg': {'type':'string'}, 'concomitant_medications': {'type':'array','items':{'type':'string'}}}
        return {'type':'object','properties':props,'required':list(self.required),'additionalProperties':False}

class ToolRegistry:
    def __init__(self): self._tools = {}
    def register(self, spec: ToolSpec):
        if spec.name in self._tools: raise ValueError('Διπλή καταχώριση εργαλείου')
        self._tools[spec.name] = spec
    def list_tools(self): return [dict(name=t.name, description=t.description, parameters=t.schema()) for t in self._tools.values()]
    def get(self, name): return self._tools.get(name)
    def select(self, intent):
        """Select a registered tool from a validated symbolic intent."""
        matches = [spec for spec in self._tools.values() if spec.intent == intent]
        if len(matches) != 1:
            raise KeyError(f'Δεν υπάρχει μοναδικό εργαλείο για την ενέργεια {intent!r}')
        return matches[0]

    def execute(self, name, params, world, context):
        spec = self.get(name)
        if spec is None: return {'status':'blocked','trace':['Άγνωστο εργαλείο.']}
        if not isinstance(params, dict): return {'status':'blocked','trace':['Μη έγκυρες παράμετροι.']}
        schema = spec.schema()
        if any(k not in schema['properties'] for k in params):
            return {'status':'blocked','trace':['Μη επιτρεπτή παράμετρος εργαλείου.']}
        missing = [key for key in spec.required if params.get(key) is None]
        if missing:
            if 'quantity' in missing:
                message = 'Ποια ποσότητα θέλετε; Χρειάζεται διευκρίνιση.'
            else:
                message = 'Ποιο αντικείμενο εννοείτε; Χρειάζεται διευκρίνιση.'
            return {'status':'clarification_required','trace':[message], 'user_message':message}
        if spec.intent == 'CHECK_STOCK' and not (params.get('object_id') or params.get('object_ids')):
            return {'status':'clarification_required','trace':['Ποιο αντικείμενο θέλετε να ελέγξω;']}
        if 'object_id' in params and (not isinstance(params['object_id'], str) or params['object_id'] not in world.objects):
            return {'status':'blocked','trace':['Άγνωστο αντικείμενο αποθήκης.']}
        if 'object_ids' in params and (not isinstance(params['object_ids'], list) or not params['object_ids'] or
                                       any(not isinstance(object_id, str) or object_id not in world.objects for object_id in params['object_ids'])):
            return {'status':'blocked','trace':['Μη έγκυρη λίστα αντικειμένων αποθήκης.']}
        if 'fallback_object_id' in params and (not isinstance(params['fallback_object_id'], str) or params['fallback_object_id'] not in world.objects):
            return {'status':'blocked','trace':['Άγνωστο εναλλακτικό αντικείμενο αποθήκης.']}
        if 'quantity' in params and (type(params['quantity']) is not int or params['quantity'] < 1):
            return {'status':'blocked','trace':['Η ποσότητα πρέπει να είναι θετικός ακέραιος.']}
        for key in ('auth_provided', 'exclude_expired'):
            if key in params and type(params[key]) is not bool:
                return {'status':'blocked','trace':['Μη έγκυρη λογική παράμετρος.']}
        for key in ('excluded_size', 'excluded_state', 'assumed_quantity_msg'):
            if key in params and not isinstance(params[key], str):
                return {'status':'blocked','trace':['Μη έγκυρη παράμετρος εργαλείου.']}
        if 'location' in params and not isinstance(params['location'], str):
            return {'status':'blocked','trace':['Μη έγκυρη τοποθεσία.']}
        if 'concomitant_medications' in params and (not isinstance(params['concomitant_medications'],list) or any(not isinstance(x,str) for x in params['concomitant_medications'])):
            return {'status':'blocked','trace':['Μη έγκυρη λίστα φαρμάκων.']}
        try:
            return plan_and_execute({'action':spec.intent,**params},world,context)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return {'status':'error','trace':['Αποτυχία εκτέλεσης εργαλείου.']}

def build_registry():
    registry=ToolRegistry()
    descriptions = {
        'FETCH': 'Μεταφέρει απόθεμα από διαθέσιμη ζώνη στον χρήστη. Απαιτούνται object_id και ρητή θετική quantity. Αλλάζει απόθεμα και κατοχή· μην το επιλέγετε για ερώτηση ή έλεγχο.',
        'GIVE': 'Παραδίδει αντικείμενο που ήδη κρατά ο χρήστης. Απαιτούνται object_id και ρητή θετική quantity. Μειώνει την κατοχή· μην το επιλέγετε για να πάρετε νέο απόθεμα.',
        'CHECK_STOCK': 'Επιστρέφει ποσότητα ανά ζώνη ή συνολικά. Απαιτεί object_id ή object_ids; location είναι προαιρετική και πρέπει να αναφέρεται. Δεν αλλάζει κατάσταση; μην το επιλέγετε για ερώτηση «πού βρίσκεται».',
        'LOCATE': 'Επιστρέφει τις ζώνες όπου υπάρχει διαθέσιμο object_id. Απαιτεί object_id. Δεν επιστρέφει πλήθος και δεν αλλάζει κατάσταση.',
        'INSPECT': 'Επιστρέφει όνομα, συνολική ποσότητα και ημερομηνίες λήξης ενός object_id. Απαιτεί object_id και δεν αλλάζει κατάσταση.',
        'PLACE': 'Τοποθετεί αντικείμενο που ήδη κρατά ο χρήστης στην τρέχουσα ζώνη. Απαιτούνται object_id και ρητή θετική quantity. Αλλάζει απόθεμα και κατοχή.',
        'OPEN': 'Ανοίγει καταχωρισμένο περιέκτη. Απαιτεί object_id και αλλάζει την κατάστασή του· μην το επιλέγετε για ερώτηση.',
        'CLOSE': 'Κλείνει καταχωρισμένο περιέκτη. Απαιτεί object_id και αλλάζει την κατάστασή του· μην το επιλέγετε για ερώτηση.',
    }
    result_fields = {
        'FETCH': ('object_id', 'name', 'quantity', 'remaining_stock', 'allocations'),
        'GIVE': ('object_id', 'name', 'quantity'),
        'CHECK_STOCK': ('name', 'quantity', 'zones', 'object_id', 'object_ids'),
        'LOCATE': ('object_id', 'name', 'zones'),
        'INSPECT': ('object_id', 'name', 'quantity', 'expiry_dates'),
        'PLACE': ('object_id', 'name', 'quantity', 'zone'),
        'OPEN': ('object_id', 'name', 'is_open'),
        'CLOSE': ('object_id', 'name', 'is_open'),
    }
    for intent,name in INTENT_TO_TOOL.items():
        required = {
            'FETCH': ('object_id', 'quantity'),
            'GIVE': ('object_id', 'quantity'),
            'PLACE': ('object_id', 'quantity'),
            'CHECK_STOCK': (),
        }.get(intent, ('object_id',))
        registry.register(ToolSpec(
            name=name,
            description=descriptions[intent],
            intent=intent,
            mutates=intent in ('FETCH','GIVE','PLACE','OPEN','CLOSE'),
            required=required,
            result_fields=result_fields[intent],
        ))
    return registry

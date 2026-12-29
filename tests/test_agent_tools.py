from src.agent import HospitalAgent, ToolStep
from src.tools.registry import build_registry
from src.persistence import SQLiteStore
from src.world import setup_initial_world
from src.context import DialogueContext


def test_registry_and_unknown_tool():
    registry=build_registry()
    assert 'inventory.fetch' in [t['name'] for t in registry.list_tools()]
    assert registry.execute('invented.tool',{},setup_initial_world(),DialogueContext())['status']=='blocked'


def test_invalid_parameters_do_not_mutate():
    world=setup_initial_world(); original=world.objects['siringa_5ml'].total_quantity
    registry=build_registry()
    assert registry.execute('inventory.fetch',{'object_id':'siringa_5ml','quantity':-2},world,DialogueContext())['status']=='blocked'
    assert registry.execute('inventory.fetch',{'object_id':'siringa_5ml','quantity':1,'evil':1},world,DialogueContext())['status']=='blocked'
    assert world.objects['siringa_5ml'].total_quantity==original


def test_multistep_success_and_dependency():
    world=setup_initial_world(); ctx=DialogueContext(); agent=HospitalAgent()
    steps=[ToolStep('inventory.check_stock',{'object_id':'siringa_5ml'}),ToolStep('inventory.fetch',{'object_id':'siringa_5ml','quantity':2},minimum_stock=10)]
    results=agent.execute_steps(steps,world,ctx)
    assert [r['status'] for r in results]==['success','success']
    assert world.objects['siringa_5ml'].total_quantity==58


def test_multistep_skips_when_condition_false():
    world=setup_initial_world(); agent=HospitalAgent()
    results=agent.execute_steps([ToolStep('inventory.check_stock',{'object_id':'siringa_5ml'}),ToolStep('inventory.fetch',{'object_id':'siringa_5ml','quantity':2},minimum_stock=1000)],world,DialogueContext())
    assert results[1]['status']=='skipped'
    assert world.objects['siringa_5ml'].total_quantity==60


def test_rbac_and_local_database(tmp_path):
    world=setup_initial_world(); store=SQLiteStore(tmp_path/'medbot.db'); agent=HospitalAgent(store=store)
    results=agent.execute_steps([ToolStep('inventory.fetch',{'object_id':'morphine','quantity':1,'auth_provided':True})],world,DialogueContext())
    assert results[0]['status']=='blocked'
    assert world.objects['morphine'].total_quantity==10
    assert store.history()[0][2]=='blocked'
    store.save_world(world)
    world.objects['morphine'].batches[0].quantity=0
    store.load_world(world)
    assert world.objects['morphine'].total_quantity==10


def test_synthetic_interaction_blocks_execution():
    world=setup_initial_world(); world.agents['user'].holding['paracetamol']=1
    result=HospitalAgent().execute_steps([ToolStep('inventory.give',{'object_id':'paracetamol','quantity':1,'concomitant_medications':['ibuprofen']})],world,DialogueContext())[0]
    assert result['status']=='blocked'
    assert world.agents['user'].holding['paracetamol']==1


def test_quantity_changing_tool_requires_explicit_quantity():
    world = setup_initial_world()
    original = world.objects['siringa_5ml'].total_quantity
    result = build_registry().execute(
        'inventory.fetch', {'object_id': 'siringa_5ml'}, world, DialogueContext()
    )
    assert result['status'] == 'clarification_required'
    assert 'ποσότητα' in result['user_message'].casefold()
    assert world.objects['siringa_5ml'].total_quantity == original
    assert world.agents['user'].holding == {}


def test_direct_planner_call_does_not_default_missing_mutation_quantity():
    from src.planner import plan_and_execute

    world = setup_initial_world()
    original = world.objects['siringa_5ml'].total_quantity
    result = plan_and_execute(
        {'action': 'FETCH', 'object_id': 'siringa_5ml'}, world, DialogueContext()
    )
    assert result['status'] == 'clarification_required'
    assert world.objects['siringa_5ml'].total_quantity == original

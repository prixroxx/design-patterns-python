"""Tests for part 5: Factory Method and Abstract Factory. Run with `python -m pytest -q`."""
import pytest

from factory import before
from factory.app import CloudRagApp, ConciseLocalRagApp, EagerCloudApp, LocalRagApp
from factory.classic import OceanKit, PrinterWorkshop, SpaceKit, WoodWorkshop, pack_box, themes
from factory.demo import KEY, QUESTION, main
from factory.parts import (
    AuthError,
    ChatModel,
    DimensionMismatch,
    Embedder,
    FakeCloud,
    HashEmbedder,
    HostedIndex,
    InMemoryStore,
    KeepOrder,
    Reranker,
    ScriptedModel,
    Space,
    VectorStore,
    dot,
)
from factory.pythonic import Registered, stack_from_functions
from factory.rag import DOCS, Assistant
from factory.settings import Settings
from factory.stacks import (
    FACTORIES,
    CloudStack,
    LocalStack,
    MismatchedStack,
    StackFactory,
    StagingStack,
    TestStack,
    UnknownEnvironment,
    build_stack,
    factory_for,
    register,
)

ENVS = sorted(FACTORIES)


def settings(env, **kw):
    return Settings(env=env, api_key=KEY, **kw)


# ---------------------------------------------------------------- the classic GoF versions

def test_classic_factory_method_lets_the_subclass_pick_the_piece():
    assert PrinterWorkshop().make_toy("rocket") == "boxed: rocket printed in PLA, supports snapped off (2.5 h)"
    assert WoodWorkshop().make_toy("rocket") == "boxed: rocket carved from neem wood, sanded and oiled (6 h)"


@pytest.mark.parametrize("kit", [SpaceKit(), OceanKit()])
def test_classic_abstract_factory_packs_one_theme(kit):
    box = pack_box(kit)
    assert themes(box) == {kit.theme}
    assert [p.kind for p in box] == ["board", "counters", "cards"]


def test_classic_mixing_factories_by_hand_mixes_themes():
    box = [SpaceKit().make_board(), OceanKit().make_counters(), SpaceKit().make_cards()]
    assert themes(box) == {"space", "ocean"}


# ---------------------------------------------------------------- the parts

def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(Space("m", 128))
    (a,), (b,) = e.embed(["nozzle temperature"]), e.embed(["nozzle temperature"])
    assert a == b
    assert dot(a, a) == pytest.approx(1.0)


def test_texts_that_share_words_are_closer():
    e = HashEmbedder(Space("m", 384))
    q, petg, tpu = e.embed([QUESTION, DOCS["petg"], DOCS["tpu"]])
    assert dot(q, petg) > dot(q, tpu)


def test_same_length_vectors_from_another_model_are_noise():
    """The reason a store has to know which model made its vectors, not just how long they are."""
    v1, v2 = HashEmbedder(Space("embed-v1", 1024)), HashEmbedder(Space("embed-v2", 1024))
    (a,), (b,) = v1.embed([DOCS["petg"]]), v2.embed([DOCS["petg"]])
    assert len(a) == len(b)
    assert abs(dot(a, b)) < 0.2  # the same text, unrelated vectors


def test_store_checks_length_on_add_and_search():
    store = InMemoryStore(Space("m", 4))
    with pytest.raises(DimensionMismatch):
        store.add(["x"], [[1.0, 0.0]], ["short"])
    with pytest.raises(DimensionMismatch):
        store.search([1.0, 0.0, 0.0])


def test_a_hosted_index_keeps_the_space_it_was_created_with():
    cloud = FakeCloud()
    HostedIndex.open(cloud, KEY, "docs", Space("embed-v1", 1024))
    again = HostedIndex.open(cloud, KEY, "docs", Space("embed-v2", 1024))
    assert again.space == Space("embed-v1", 1024)


def test_hosted_parts_need_a_key():
    with pytest.raises(AuthError):
        HostedIndex.open(FakeCloud(), None, "docs", Space("embed-v1", 1024))


# ---------------------------------------------------------------- Factory Method

def test_factory_method_app_answers_with_parts_its_subclass_chose():
    app = LocalRagApp()
    app.ingest(DOCS)
    a = app.ask(QUESTION)
    assert a.sources[0] == "petg"
    assert app.embedder.space == app.store.space == Space("local-hash", 384)


def test_factory_method_parts_are_made_when_first_used():
    app = LocalRagApp()
    assert "model" not in vars(app)
    app.model
    assert "model" in vars(app) and app.model is app.model  # made once


def test_cloud_subclass_sets_what_it_needs_before_anything_is_made():
    cloud = FakeCloud()
    app = CloudRagApp(cloud, KEY)
    assert cloud.requests == []  # nothing made yet
    app.ingest(DOCS)
    assert app.ask(QUESTION).sources[0] == "petg"


def test_eager_factory_methods_in_init_break_subclasses():
    """The classic trap: the base __init__ calls a factory method before the subclass has set its fields."""
    with pytest.raises(AttributeError, match="cloud"):
        EagerCloudApp(FakeCloud(), KEY)


def test_a_second_reason_to_subclass_changes_only_the_prompt():
    app = ConciseLocalRagApp()
    app.ingest(DOCS)
    app.ask(QUESTION)
    assert app.model.prompts[-1].startswith("Answer in one short sentence.")


# ---------------------------------------------------------------- Abstract Factory: one contract, every family

@pytest.mark.parametrize("env", ENVS)
def test_every_family_builds_a_matched_stack(env):
    stack = build_stack(settings(env), cloud=FakeCloud())
    assert isinstance(stack.model, ChatModel)
    assert isinstance(stack.embedder, Embedder)
    assert isinstance(stack.store, VectorStore)
    assert isinstance(stack.reranker, Reranker)
    assert stack.embedder.space == stack.store.space
    assert stack.built_by == env


@pytest.mark.parametrize("env", ENVS)
def test_one_assistant_works_on_every_family(env):
    assistant = Assistant(build_stack(settings(env), cloud=FakeCloud()))
    assistant.ingest(DOCS)
    a = assistant.answer(QUESTION)
    assert a.sources[0] == "petg"
    assert "PETG" in a.text


@pytest.mark.parametrize("env", ["test", "dev"])
def test_offline_families_never_touch_the_cloud(env):
    cloud = FakeCloud()
    assistant = Assistant(build_stack(Settings(env=env), cloud=cloud))  # no key needed
    assistant.ingest(DOCS)
    assistant.answer(QUESTION)
    assert cloud.requests == []


def test_every_part_of_a_cloud_stack_uses_the_same_cloud_and_key():
    cloud = FakeCloud()
    assistant = Assistant(build_stack(settings("prod"), cloud=cloud))
    assistant.ingest(DOCS)
    assistant.answer(QUESTION)
    assert cloud.requests == ["open index docs", "embed embed-v1 x5", "upsert docs x5", "embed embed-v1 x1",
                              "query docs", "rerank x4", "chat hosted-large"]


def test_a_cloud_family_without_a_key_fails_at_startup():
    cloud = FakeCloud()
    with pytest.raises(AuthError, match="LLM_API_KEY"):
        factory_for(Settings(env="prod"), cloud=cloud)
    assert cloud.requests == []


def test_staging_overrides_two_members_and_inherits_the_rest():
    stack = build_stack(settings("staging"), cloud=FakeCloud())
    assert isinstance(factory_for(settings("staging")), CloudStack)
    assert stack.model.name == "hosted-small"
    assert stack.store.name == "docs-staging"
    assert stack.embedder.space == Space("embed-v1", 1024)


def test_an_old_index_and_a_new_embedder_fail_at_build_time():
    cloud = FakeCloud()
    Assistant(build_stack(settings("prod"), cloud=cloud)).ingest(DOCS)
    with pytest.raises(MismatchedStack, match="holds embed-v1/1024 vectors, but the embedder makes embed-v2/1024"):
        build_stack(settings("prod", embed_model="embed-v2"), cloud=cloud)


def test_a_new_index_name_for_the_new_embedder_works():
    cloud = FakeCloud()
    Assistant(build_stack(settings("prod"), cloud=cloud)).ingest(DOCS)
    stack = build_stack(settings("prod", embed_model="embed-v2", index="docs-v2"), cloud=cloud)
    assert stack.store.space == Space("embed-v2", 1024)


def test_a_test_can_swap_one_part_and_keep_the_family():
    model = ScriptedModel(["Two hundred and forty, give or take."])
    assistant = Assistant(TestStack(model=model).build())
    assistant.ingest(DOCS)
    assert assistant.answer(QUESTION).text == "Two hundred and forty, give or take."
    assert DOCS["petg"] in model.prompts[0]


def test_families_that_predate_the_reranker_get_the_default():
    assert isinstance(LocalStack().build().reranker, KeepOrder)


def test_an_abstract_factory_cannot_be_built_half_done():
    class NoStore(StackFactory):
        def create_model(self): ...
        def create_embedder(self): ...

    with pytest.raises(TypeError, match="create_store"):
        NoStore()


# ---------------------------------------------------------------- choosing the family

def test_registry_knows_the_four_environments():
    assert FACTORIES == {"test": TestStack, "dev": LocalStack, "staging": StagingStack, "prod": CloudStack}


def test_an_unknown_environment_is_an_error_that_lists_the_known_ones():
    with pytest.raises(UnknownEnvironment, match="APP_ENV='prdo'; known environments: dev, prod, staging, test"):
        factory_for(settings("prdo"))


def test_an_environment_cannot_be_registered_twice():
    with pytest.raises(ValueError, match="already has a factory"):
        register("prod")(LocalStack)


def test_settings_read_one_variable_with_one_default():
    assert Settings.from_env({}).env == "dev"
    assert Settings.from_env({"APP_ENV": " Staging\n"}).env == "staging"
    assert Settings.from_env({"ENV": "prod"}).env == "dev"  # the other team's variable means nothing now
    s = Settings.from_env({"APP_ENV": "prod", "LLM_API_KEY": "sk-secret", "EMBED_MODEL": "embed-v2"})
    assert (s.api_key, s.embed_model) == ("sk-secret", "embed-v2")


def test_settings_never_print_the_key():
    assert "sk-secret" not in repr(Settings(api_key="sk-secret"))


# ---------------------------------------------------------------- the Pythonic versions

@pytest.mark.parametrize("env", ["test", "dev"])
def test_function_families_build_the_same_stacks(env):
    a = stack_from_functions(Settings(env=env))
    b = build_stack(Settings(env=env))
    assert a.describe() == b.describe()


def test_init_subclass_registers_without_a_decorator():
    class Laptop(Registered, env="laptop"):
        create_model = LocalStack.create_model
        create_embedder = LocalStack.create_embedder
        create_store = LocalStack.create_store

    assert Registered.registry["laptop"] is Laptop
    assert Laptop().build().built_by == "laptop"


# ---------------------------------------------------------------- characterisation: what before.py really does

def test_before_staging_with_one_variable_mixes_families():
    """Bug 1. APP_ENV=staging: hosted model and index, local embedder. Fine at startup, broken at the first question."""
    old = before.Assistant({"APP_ENV": "staging", "LLM_API_KEY": KEY}, FakeCloud())
    assert old.embedder.space == Space("local-hash", 384)
    assert old.store.space == Space("embed-v1", 1024)
    with pytest.raises(DimensionMismatch):
        old.answer(QUESTION)


def test_before_a_typo_gets_production():
    """Bug 2. APP_ENV=prdo falls through every else branch into production."""
    old = before.Assistant({"APP_ENV": "prdo", "ENV": "prdo", "LLM_API_KEY": KEY}, FakeCloud())
    assert old.model.name == "hosted-large"
    assert old.store.name == "docs"


def test_before_an_embedder_upgrade_gives_wrong_answers_quietly():
    cloud = FakeCloud()
    Assistant(build_stack(settings("prod"), cloud=cloud)).ingest(DOCS)
    v2 = {"APP_ENV": "prod", "ENV": "prod", "LLM_API_KEY": KEY, "EMBED_MODEL": "embed-v2"}
    a = before.Assistant(v2, cloud).answer(QUESTION)  # no error...
    assert a.sources[0] != "petg"  # ...and the wrong document


def test_after_the_factory_gets_all_three_right():
    assert build_stack(Settings.from_env({"APP_ENV": "staging", "LLM_API_KEY": KEY}), cloud=FakeCloud()).embedder.space.model == "embed-v1"
    with pytest.raises(UnknownEnvironment):
        build_stack(Settings.from_env({"APP_ENV": "prdo", "LLM_API_KEY": KEY}))
    cloud = FakeCloud()
    Assistant(build_stack(settings("prod"), cloud=cloud)).ingest(DOCS)
    with pytest.raises(MismatchedStack):
        build_stack(Settings.from_env({"APP_ENV": "prod", "LLM_API_KEY": KEY, "EMBED_MODEL": "embed-v2"}), cloud=cloud)


def test_demo_runs(capsys):
    main()
    out = capsys.readouterr().out
    assert out.count("==") == 5
    assert "UnknownEnvironment" in out and "MismatchedStack" in out and "DimensionMismatch" in out

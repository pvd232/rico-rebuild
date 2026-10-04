"""Initial MIL teacher training as an independent resumable Viper component."""

from rico.stages.shared_program.components import apply_components
import numpy as np
from viper.stages import StageContext, train
from viper.resume import (
    ResumeState,
    DataLoaderResumeState,
    DataLoaderConfiguration,
    save_resume_state,
)
from viper.randomness import capture_main_process_rng
from rico.stages.shared_program.config import CellTeacherConfig
from rico.domain.shared_program.inputs import (
    read_manifest,
    load_tensor_input,
    load_response_data,
)
from rico.domain.shared_program.teacher import ResidentCellPool, cell_bank
from rico.domain.shared_program.training import (
    TrainingRecipe,
    initialize_teacher,
    restore_teacher,
)
from rico.domain.shared_program.serialization import file_sha256, save_tensor_file


@train(config=CellTeacherConfig)
def initialize_cell_teacher(context: StageContext[CellTeacherConfig]) -> None:
    manifest = read_manifest(context.inputs["manifest"])
    data = load_response_data(context.inputs["response_data"], manifest)
    state = load_tensor_input("dependency", context.inputs["dependency"], manifest)
    if "keys" in state or state["basis"].shape[1] != 128:
        raise ValueError("Expected untrained rank-128 response dependencies")
    state = apply_components(state, context.inputs)
    pool = ResidentCellPool(
        **load_tensor_input("cell_pool", context.inputs["cell_pool"], manifest)
    )
    recipe = TrainingRecipe(
        seed=context.config.seed,
        teacher_initial_epochs=context.config.epochs,
    )
    checkpoint = initialize_teacher(
        data,
        state,
        pool,
        recipe,
        progress=lambda row: print("TEACHER", row["epoch"], row["losses"], flush=True),
    )
    checkpoint["input_sha256"] = {k: file_sha256(v) for k, v in context.inputs.items()}
    save_tensor_file(context.outputs["model"], checkpoint)
    save_resume_state(
        context.outputs["resume_state"],
        ResumeState(
            optimizer_state=dict(
                optimizer=checkpoint["optimizer"], teacher=checkpoint["teacher"]
            ),
            main_process_rng=capture_main_process_rng(
                context.numpy_generators, capture_legacy_global=True
            ),
            dataloader=DataLoaderResumeState(
                configuration=DataLoaderConfiguration(workers=0),
                state_dict=dict(completed_epoch=25, pool_seen=pool.seen),
            ),
        ),
    )
    model, _ = restore_teacher(data, state, pool, recipe, checkpoint)
    _, prediction = cell_bank(model, data.fit_view(state), pool, "all")
    target = (state["memory"] - state["memory_mean"]) / state["memory_std"]
    np.savez_compressed(
        context.outputs["predictions"],
        prediction=prediction.cpu().numpy(),
        target=target.cpu().numpy(),
    )

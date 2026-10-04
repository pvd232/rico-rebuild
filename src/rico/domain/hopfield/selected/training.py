"""Training equations and TUNE policy selection for the frozen asymmetric architecture."""

import torch
from .retrieval import views, calibrated_weights, REGIMES, TOPKS
from .objectives import loss_terms, weighted_loss, LossWeights, row_correlation
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch


def similarity(model, family, key):
    query = model(views(family).detach().requires_grad_(True))
    donor = model(views(torch.zeros_like(key), key).detach().requires_grad_(True))
    return query @ donor.T


@torch.no_grad()
def select_policy(sim, values, shift, target, epoch):
    best = {"tune_PD": -float("inf")}
    prediction = None
    for k in TOPKS:
        for regime in REGIMES:
            policy = dict(epoch=epoch, topk=k, regime=regime[0])
            candidate = calibrated_weights(sim, policy) @ values + shift
            score = float(row_correlation(candidate, target).mean())
            if score > best["tune_PD"]:
                best, prediction = dict(policy, tune_PD=score), candidate
    return best, prediction


def calibrate_loss(data, key, reference, settings):
    configure_reproducible_torch(123457, key.device, fast_cuda=False)
    model = HopfieldEncoder(192, settings.hidden_dim, settings.latent_dim).to(
        key.device
    )
    local = dict(data, training_temperature=settings.training_temperature)
    sim = similarity(model, data["family_fit"], key)
    terms, _, _ = loss_terms(sim, reference, local, "fit", data["policies"]["123457"])
    norms = {}
    for name in ("donor_kl", "matched_gene_mse"):
        derivatives = torch.autograd.grad(
            terms[name], tuple(model.parameters()), retain_graph=True
        )
        norms[name] = float(torch.cat([v.flatten() for v in derivatives]).norm())
        if not 0 < norms[name] < float("inf"):
            raise ValueError("Invalid FIT gradient norm")
    weights = LossWeights(
        donor_kl=1.0,
        matched_gene_mse=0.1 * norms["donor_kl"] / norms["matched_gene_mse"],
    )
    return weights, norms


def fit_encoder(
    data,
    key,
    reference,
    weights,
    queries,
    tune_truth,
    config,
    *,
    measure_loss=None,
    measure_selection=None,
):
    configure_reproducible_torch(config.seed, key.device, fast_cuda=False)
    model = HopfieldEncoder(192, config.hidden_dim, config.latent_dim).to(key.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=key.is_cuda,
    )
    data = dict(data, training_temperature=config.training_temperature)
    policy = data["policies"][str(config.seed)]
    best = {"tune_PD": -float("inf")}
    best_state, selected_prediction, history = None, None, []
    # Epoch e observes the model after exactly e updates, preserving the original schedule.
    for epoch in range(config.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        sim = similarity(model, data["family_fit"], key)
        terms, _, _ = loss_terms(sim, reference, data, "fit", policy)
        loss = weighted_loss(terms, weights)
        if measure_loss is not None:
            measure_loss(sim.detach(), reference, data, policy, weights, epoch)
        if epoch == 1 or (epoch > 0 and epoch % 10 == 0):
            with torch.no_grad():
                tune_sim = similarity(model, queries["family_tune"], key)
                candidate, prediction = select_policy(
                    tune_sim, data["values"], queries["shift_tune"], tune_truth, epoch
                )
            if measure_selection is not None:
                measure_selection(prediction, tune_truth, epoch)
            history.append(candidate)
            print("HOPFIELD_TUNE", epoch, candidate["tune_PD"], flush=True)
            if candidate["tune_PD"] > best["tune_PD"]:
                best = candidate
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                selected_prediction = prediction.detach().cpu().clone()
        if epoch < config.epochs:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not bool(torch.isfinite(norm)) or not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite Hopfield update")
            optimizer.step()
    if best_state is None:
        raise ValueError("No TUNE checkpoint selected")
    checkpoint = dict(
        state_dict=best_state,
        policy=best,
        seed=config.seed,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        loss_weights=weights.model_dump(),
    )
    terminal = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        completed_epoch=config.epochs,
    )
    return checkpoint, terminal, selected_prediction, history

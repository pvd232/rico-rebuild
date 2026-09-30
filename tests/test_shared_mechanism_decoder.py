import torch

from rico.domain.shared_mechanism_decoder import SharedMechanismDecoder, CalibratedSharedMechanismDecoder


def test_shared_decoder_calibration_direction_gradients_and_replay():
    torch.manual_seed(734)
    basis=torch.randn(17,9)*.04
    coefficients=torch.randn(5,9,requires_grad=True)
    activity=torch.randn(5,17,3,requires_grad=True)
    m=SharedMechanismDecoder(basis,3,width=8)
    receipt=m.calibrate(coefficients,activity)
    assert abs(receipt['initial_mechanism_relative_RMS']-.5)<1e-5
    assert abs(receipt['factor_block_RMS']-1)<1e-5
    assert abs(receipt['activity_block_RMS']-1)<1e-5
    y=m(coefficients,activity)
    off=m(coefficients,torch.zeros_like(activity))
    torch.testing.assert_close(off,2*coefficients@basis.T,rtol=1e-5,atol=1e-6)
    y.square().mean().backward()
    assert coefficients.grad.norm()>0 and activity.grad.norm()>0
    # Every mixed hidden unit sees both input blocks; no disjoint branch units.
    assert m.input.weight[:,:9].norm(dim=1).min()>0
    assert m.input.weight[:,9:].norm(dim=1).min()>0
    with torch.no_grad():m.input.weight.mul_(3);m.output.weight.mul_(3)
    m.constrain();assert max(m.geometry()[k] for k in ('input_spectral','output_spectral'))<1.500001
    other=SharedMechanismDecoder(basis,3,width=8);other.load_state_dict(m.state_dict())
    torch.testing.assert_close(other(coefficients,activity),m(coefficients,activity))


def test_target_permutation_preserves_initial_effect_norm():
    torch.manual_seed(41)
    basis=torch.randn(19,8);coeff=torch.randn(4,8);activity=torch.randn(4,19,3)
    m=SharedMechanismDecoder(basis,3);m.calibrate(coeff,activity)
    off=m(coeff,torch.zeros_like(activity));real=m(coeff,activity)-off
    perm=torch.randperm(19);null=m(coeff,activity[:,perm])-off
    torch.testing.assert_close(real.square().sum(1),null.square().sum(1),rtol=1e-5,atol=1e-5)


def test_calibration_constraint_keeps_linear_transfer_and_joint_gradients():
    torch.manual_seed(823)
    basis=torch.randn(23,11)*.04
    coefficients=torch.randn(5,11,requires_grad=True)
    activity=torch.randn(5,23,4,requires_grad=True)
    model=CalibratedSharedMechanismDecoder(basis,4,width=9)
    model.calibrate(coefficients,activity)
    with torch.no_grad():
        model.input.weight.add_(torch.randn_like(model.input.weight)*.03)
        model.output.weight.add_(torch.randn_like(model.output.weight)*.03)
    model.constrain()
    geometry=model.geometry()
    assert geometry['max_factor_gain_error']<2e-5
    assert max(geometry['input_spectral'],geometry['output_spectral'])<1.50001
    wp,wm=model.output.weight.chunk(2,-1)
    linear=(.5*(wp-wm)@model.input.weight[:,:11]).flatten()*model.output_scale*model.factor_scale
    torch.testing.assert_close(2*(coefficients*linear)@basis.T,2*coefficients@basis.T,rtol=1e-5,atol=1e-6)
    output=model(coefficients,activity)
    output.square().mean().backward()
    assert coefficients.grad.norm()>0 and activity.grad.norm()>0
    assert model.input.weight.grad[:,11:].norm()>0
    assert model.output.weight.grad.norm()>0

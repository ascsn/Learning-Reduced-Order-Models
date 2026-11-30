"""Work in progress: packed LROM forward model, physical prior and elastic target."""
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from kd_all_coefficients import BASE, evaluate_signed_kd
from kd_physics_prior import CENTER, WIDTH, MASS, CHARGE, DIFFUSENESS, RADII, REFERENCE

ALL_RADII = [1, 4, 7, 10, 13]
ALL_DIFFUSENESS = [2, 5, 8, 11, 14]
RADIUS_FLOOR = 1.0
DIFFUSENESS_FLOOR = .12


def local_parameters(a,z,e,coefficients):
    return evaluate_signed_kd(a,z,e,coefficients,jnp)


def prior_interior(state):
    radii, diffuseness = jnp.array(RADII), jnp.array(DIFFUSENESS)
    omega = local_parameters(MASS,CHARGE,20.,state[:37])
    reference = jnp.asarray(REFERENCE)
    def rates(coeff):
        return coeff[20]+coeff[21]*jax.nn.sigmoid((coeff[22]-MASS)/coeff[23])
    damping = rates(state)
    r = omega[:,radii]
    d = omega[:,diffuseness]
    valid = (jnp.isfinite(omega).all() & jnp.all(r>=RADIUS_FLOOR)
             & jnp.all(d>=DIFFUSENESS_FLOOR) & jnp.all(damping>0))
    penalties = jnp.sum(((r-reference[:,radii])/.45)**2,axis=1)
    penalties += jnp.sum(((d-reference[:,diffuseness])/.10)**2,axis=1)
    penalties += ((damping-rates(BASE))/.006)**2
    return jnp.where(valid,-.5*(jnp.sum(((state-CENTER)/WIDTH)**2)+penalties.mean()),-jnp.inf)


@jax.jit
def log_prior_jax(state):
    valid = jnp.isfinite(state).all() & (state[23]>0)
    return jax.lax.cond(valid,prior_interior,lambda _: jnp.asarray(-jnp.inf,state.dtype),state)


def build_target(models,point_count,likelihood):
    """Return a forward prediction and scalar posterior in scaled coordinates.

    Scaled coordinates are affine, state = CENTER + WIDTH * coordinates.
    Their fixed Jacobian changes the log density by an irrelevant constant.
    Hard constraints retain the same support as the NumPy run.
    """
    prepared = [(tuple(jnp.asarray(cases.T)),jnp.asarray(ids),forward,
                 local_parameters(*cases.T,BASE)) for _,cases,ids,_,forward in models]
    radii, diffuseness = jnp.array(ALL_RADII),jnp.array(ALL_DIFFUSENESS)
    def predict(state):
        predictions = jnp.zeros(point_count,dtype=state.dtype)
        valid = jnp.asarray(True)
        for case,ids,forward,reference in prepared:
            omega = local_parameters(*case,state[:37])
            physical = (jnp.isfinite(omega).all() & jnp.all(omega[:,radii]>=RADIUS_FLOOR)
                        & jnp.all(omega[:,diffuseness]>=DIFFUSENESS_FLOOR))
            safe = jax.lax.cond(physical,lambda _: omega,lambda _: reference,None)
            values = forward(safe[None])[0]
            predictions = predictions.at[ids].set(values)
            valid &= physical & jnp.isfinite(values).all()
        return predictions,valid
    def posterior(coordinates):
        state = CENTER+WIDTH*coordinates
        prior = log_prior_jax(state)
        def with_prior(candidate):
            prediction, valid = predict(candidate)
            like = likelihood(prediction[None],jnp.exp(candidate[37:])[None])[0]
            return jnp.where(valid & jnp.isfinite(like),prior+like,-jnp.inf)
        return jax.lax.cond(jnp.isfinite(prior),with_prior,
                            lambda _: jnp.asarray(-jnp.inf,state.dtype),state)
    return jax.jit(predict),jax.jit(posterior)


def groups(frame):
    cases = frame[["A","Z","energy_MeV"]].drop_duplicates().to_numpy()
    for tag,limits in [("low_energy",(5.,12.)),("mid_energy",(12.,30.))]:
        yield tag,cases[(cases[:,2]>=limits[0])&(cases[:,2]<=limits[1])]
    for a,z,e in cases[cases[:,2]>30]:
        yield f"A{int(a)}_Z{int(z)}_E{e:g}",np.array([[a,z,e]])


def build_forward(model, cases, point_cases, angles, is_ay):
    from lrom.observables import ElasticCrossSectionKernel

    packed = model._packed_online
    if not hasattr(packed,"matrices"):
        raise ValueError("Expected padded emulator")
    p = model.problem
    systems = [p.system(dict(A=int(a), Z=int(z), E=float(e))) for a,z,e in cases]
    k = np.array([row.wave_number for row in systems])
    energy = np.array([row.com_energy for row in systems])
    r = jnp.asarray(packed.selected_s[None,:,:]/k[:,None,None])
    lk = ElasticCrossSectionKernel.build(angles,1.,p.l_max)
    leg,assoc = map(jnp.asarray,(lk.legendre.T,lk.associated_legendre.T))
    channel_spin = jnp.asarray(packed.spins[:,None])
    attrs = ["selected_reference","feature_scales","matrices","vectors",
             "boundary_reference","boundary_vectors","derivative_reference","derivative_vectors",
             "h_minus","h_plus","dh_minus","dh_plus","plus_indices","minus_indices"]
    ref,scale,mat,vec,br,bv,dr,dv,hm,hp,dhm,dhp,plus,minus = [
        jnp.asarray(getattr(packed,key)) for key in attrs]
    controls = jnp.asarray(cases[:,None,:]-packed.auxiliary_reference) if model.control_inputs else None
    if controls is not None:
        controls = jnp.broadcast_to(controls,(len(cases),len(packed.channels),len(model.control_inputs)))
    identity = jnp.eye(mat.shape[-1],dtype=mat.dtype)
    ell = jnp.arange(p.l_max+1)
    k_pt = jnp.asarray(k[point_cases])
    case_idx = jnp.asarray(point_cases)
    is_ay = jnp.asarray(is_ay)
    denominator_e = jnp.asarray(energy[:,None,None])

    def evaluate(omega):
        vv,rv,av,wv,rwv,awv,wd,rd,ad,vso,rso,aso,wso,rwso,awso = (
            omega[:,:,i,None,None] for i in range(15))
        def ws(radius,diffuseness):
            f = jax.nn.sigmoid((radius-r)/diffuseness)
            return f,-f*(1-f)/diffuseness
        v,_ = ws(rv,av)
        w,_ = ws(rwv,awv)
        _,s = ws(rd,ad)
        _,so = ws(rso,aso)
        _,iso = ws(rwso,awso)
        central = -vv*v-1j*wv*w+4j*ad*wd*s
        spin = 2*channel_spin*(vso*so+1j*wso*iso)/r
        features = (central+spin)/denominator_e-ref
        if controls is not None:
            features = jnp.concatenate([features,jnp.broadcast_to(controls,
                                            (len(omega),*controls.shape))],axis=-1)
        features = features/scale
        lhs = identity+jnp.einsum("bcqf,qfij->bcqij",features,mat)
        rhs = jnp.einsum("bcqf,qfi->bcqi",features,vec)
        coordinates = jnp.linalg.solve(lhs,rhs[...,None])[...,0]
        boundary = br+jnp.einsum("bcqi,qi->bcq",coordinates,bv)
        derivative = dr+jnp.einsum("bcqi,qi->bcq",coordinates,dv)
        s_matrix = -(dhm*boundary-derivative*hm)/(dhp*boundary-derivative*hp)
        sp = s_matrix[:,case_idx,:][:,:,plus]
        sm = s_matrix[:,case_idx,:][:,:,minus]
        a = jnp.sum(((ell+1)*(sp-1)+ell*(sm-1))*leg,axis=-1)/(2j*k_pt)
        b = jnp.sum((sp-sm)*assoc,axis=-1)/(2j*k_pt)
        intensity = jnp.abs(a)**2+jnp.abs(b)**2
        ay = 2*jnp.imag(jnp.conj(a)*b)/jnp.maximum(intensity,1e-300)
        return jnp.where(is_ay,ay,10*intensity)
    return jax.jit(evaluate)


def load_groups(frame, model_dir):
    targets = frame[["A","Z","energy_MeV"]].to_numpy()
    models = []
    for name,cases in groups(frame):
        if not len(cases):
            continue
        with (model_dir/name/"model.pkl").open("rb") as stream:
            model = pickle.load(stream)
        by_case = {tuple(c): i for i,c in enumerate(cases)}
        ids = np.array([i for i,c in enumerate(targets) if tuple(c) in by_case],int)
        if name=="mid_energy":
            ids = ids[targets[ids,2]>12]
        point_cases = np.array([by_case[tuple(targets[i])] for i in ids])
        points = frame.iloc[ids]
        compute = build_forward(model,cases,point_cases,points.angle_cm_deg.to_numpy(),
                                points.observable.eq("Ay").to_numpy())
        models.append((model,cases,ids,point_cases,compute))
    assert np.array_equal(np.sort(np.concatenate([g[2] for g in models])),np.arange(len(frame)))
    return models


def make_likelihood(data):
    record,count = pd.factorize(data.record_id)
    record = jnp.asarray(record)
    ay = jnp.asarray(data.observable.eq("Ay").to_numpy())
    y,sigma,tau = (jnp.asarray(data[column].to_numpy()) for column in
                   ("observed","sigma","normalization_fraction"))
    y_log = jnp.log(jnp.where(ay,1.,y))
    variance = jnp.where(ay,sigma**2,jnp.log1p((sigma/jnp.where(ay,1.,y))**2))
    tau_log = jnp.sqrt(jnp.log1p(tau**2))

    def row(p,scales):
        discrepancy = jnp.where(ay,scales[1],scales[0])
        v = variance+discrepancy**2
        # Keep the unused cross-section branch away from the log floor.
        # Negative Ay is valid, and differentiating log(1e-300) twice in
        # the inactive branch can contaminate the full Hessian.
        elastic_prediction = jnp.where(ay,1.,jnp.maximum(p,1e-300))
        residual = jnp.where(ay,p-y,jnp.log(elastic_prediction)-y_log)
        correlated = jnp.where(ay,tau*p,tau_log)
        def total(x):
            return jax.ops.segment_sum(x,record,num_segments=len(count))
        denominator = 1+total(correlated**2/v)
        projection = total(correlated*residual/v)
        return -.5*(jnp.sum(residual**2/v+jnp.log(v))+
                    jnp.sum(jnp.log(denominator)-projection**2/denominator))
    return jax.jit(jax.vmap(row))

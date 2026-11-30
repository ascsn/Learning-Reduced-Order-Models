"""Work in progress. KD-centered signed prior with checks in local optical-potential units."""
import numpy as np
from scipy.special import expit
from kd_all_coefficients import BASE, kd_parameters_signed

CENTER = np.r_[BASE,np.log([.18,.124])]
WIDTH = np.r_[.30*abs(BASE),.85,.85]
WIDTH[[20,21,22,23]] = [.0045,.004,25.,3.]
WIDTH[[10,12,25,27,32,34]] = [.09,.09,.09,.09,.09,.09]
RADII = [1,7,10]
DIFFUSENESS = [2,8,11]
ANCHORS = np.array([(24,12),(40,20),(56,26),(90,40),(120,50),
                    (144,60),(156,64),(176,70),(208,82)],float)
MASS, CHARGE = ANCHORS.T
REFERENCE = kd_parameters_signed(MASS,CHARGE,20.,BASE)

def d2(coefficients):
    b = coefficients
    return b[20]+b[21]*expit((b[22]-MASS)/b[23])

def log_prior(state):
    if not np.isfinite(state).all() or state[23]<=0:
        return -np.inf
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        omega = kd_parameters_signed(MASS,CHARGE,20.,state[:37])
        rates = d2(state)
        if (not np.isfinite(omega).all() or (omega[:,RADII]<1.).any()
                or (omega[:,DIFFUSENESS]<.12).any() or (rates<=0).any()):
            return -np.inf
        geometry = np.column_stack((
            (omega[:,RADII]-REFERENCE[:,RADII])/.45,
            (omega[:,DIFFUSENESS]-REFERENCE[:,DIFFUSENESS])/.10))
        damping = (rates-d2(BASE))/.006
        return -.5*(np.sum(((state-CENTER)/WIDTH)**2)+
                    np.mean(np.sum(geometry**2,axis=1)+damping**2))

def inspect_prior(rng):
    candidates = CENTER+rng.normal(size=(2048,39))*WIDTH
    weights = np.array([log_prior(s)+.5*np.sum(((s-CENTER)/WIDTH)**2) for s in candidates])
    weights = np.exp(weights)
    ids = rng.choice(len(candidates),512,p=weights/weights.sum())
    draws = candidates[ids]
    ca = np.array([kd_parameters_signed(40,20,20.,row[:37]) for row in draws])
    damping = np.array([d2(s) for s in draws])
    q = lambda x: np.quantile(x,[.05,.50,.95],axis=0).tolist()
    absorption = np.array([kd_parameters_signed(MASS,CHARGE,e,row[:37])[:,6]
                           for row in draws for e in (10.,25.,50.)]).reshape(-1,3,len(MASS))
    return dict(D2_center=q(draws[:,22]),D2_width=q(draws[:,23]),
                Ca40_surface_radius_fm=q(ca[:,7]),Ca40_surface_diffuseness_fm=q(ca[:,8]),
                anchor_mass_numbers=MASS.tolist(),D2_anchor_curves=q(damping),
                absorption_energies_MeV=[10,25,50],surface_absorption_MeV=q(absorption))

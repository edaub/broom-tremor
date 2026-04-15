import numpy as np
from scipy.integrate import solve_ivp
import hashlib

def contact_strength_distribution(x, a_min, a_max):
    assert a_max >= a_min
    assert x >= 0.
    assert x <= 1.
    return a_min/(1.-x*(1.-a_min/a_max))



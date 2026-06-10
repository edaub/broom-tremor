import numpy as np
from scipy.integrate import solve_ivp
import hashlib

def contact_strength_distribution(x, a_min, a_max):
    assert a_max >= a_min
    assert x >= 0.
    assert x <= 1.
    return a_min/(1.-x*(1.-a_min/a_max))

class broom_tremor(object):
    def __init__(self, **params):
        self.n_contacts = params['n_contacts']
        self.a_min = params['a_min']
        self.a_max = params['a_max']
        assert self.a_max >= self.a_min
        self.gamma = params['gamma']
        self.v0 = params['v0']
        self.inv_m = 1./params["m"]
        self.k = params["k"]
        self.sigma_d = params["sigma_d"]
        if "seed" in params.keys():
            self.seed = int(hashlib.md5(str(params["seed"]).encode()).hexdigest(), 16)
        else:
            self.seed = np.random.SeedSequence().entropy
        self._init_contacts()
        
    def _init_contacts(self):
        self.contact_seeds = np.random.SeedSequence(self.seed).spawn(self.n_contacts)
        self.contact_generators = [np.random.default_rng(seed) for seed in self.contact_seeds]
        
    def contact_strength(self, x):
        assert x >= 0.
        
        strength = 0.
        self._init_contacts()
        
        for gen in self.contact_generators:
            cum_sum = 0.
            while cum_sum <= x:
                last = contact_strength_distribution(gen.random(), self.a_min, self.a_max)
                cum_sum += last
            strength += x - cum_sum + last
        
        return self.gamma*strength
    
    def _check_params(self, y):
        
        assert len(y) == 2
        
        x = y[0]
        v = y[1]
        
        if v < 0:
            print("Negative {}".format(v))
        assert x >= 0.
        
        return x, v
    
    def __call__(self, t, y):
        # unpack y variables
        
        assert t >= 0., "Time must be non-negative"
        
        print("Current time: {}".format(t))
        
        x, v = self._check_params(y)
        
        dydt = np.zeros(2)
        
        dydt[0] = v
        dydt[1] = (self.k*(self.v0*t - x) - self.contact_strength(x) - self.sigma_d*np.log((v+self.v0)/self.v0))*self.inv_m
        
        return dydt
        
    def jac(self, t, y):
        
        assert t >= 0., "Time must be non-negative"
        
        x, v = self._check_params(y)
        
        jac = np.zeros((2,2))
        
        jac[0,1] = 1.
        jac[1,0] = -(self.k + self.n_contacts*self.gamma)*self.inv_m
        jac[1,1] = -self.sigma_d/(v + self.v0)*self.inv_m
        
        return jac



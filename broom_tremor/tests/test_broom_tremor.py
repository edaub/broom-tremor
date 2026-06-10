from ..broom_tremor import broom_tremor, contact_strength_distribution
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
import numpy as np

def test_contact_strength_distribution():
    assert_allclose(contact_strength_distribution(0., 1.e-6, 1.e-5), 1.e-6)
    assert_allclose(contact_strength_distribution(1., 1.e-6, 1.e-5), 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(-1., 1.e-6, 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(2., 1.e-6, 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(1., 1.e-4, 1.e-5)
    
    a_min = 1.e-6
    a_max = 2.e-5
    
    def f(x):
        return x**-2
    
    c = 1./quad(f, a_min, a_max)[0]
    
    def f2(x):
        return c*quad(f, a_min, x)[0] - 0.5
    
    assert_allclose(brentq(f2, a_min, a_max), contact_strength_distribution(0.5, a_min, a_max), atol=1.e-10, rtol=1.e-8)

def test_contact_strength():

    class fake_rng(object):
        def random(self):
            return 0.5
            
    class broom_tremor2(broom_tremor):
        def _init_contacts(self):
            self.contact_generators = [fake_rng()]*self.n_contacts

    a_min=1.e-6
    a_max=1.e-5
    x = 1.e-7

    contact = contact_strength_distribution(0.5, a_min, a_max)

    bt = broom_tremor2(n_contacts=10, a_min=a_min, a_max=a_max, gamma=10., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)

    assert_allclose(bt.contact_strength(x), 10.*10.*x)
    
    bt = broom_tremor2(n_contacts=100, a_min=a_min, a_max=a_max, gamma=10., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    assert_allclose(bt.contact_strength(x), 100.*10.*x)
    
    bt = broom_tremor2(n_contacts=10, a_min=a_min, a_max=a_max, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    assert_allclose(bt.contact_strength(x), 10.*20.*x)
    
    x = contact + 1.e-7
    
    bt = broom_tremor2(n_contacts=1, a_min=a_min, a_max=a_max, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    assert_allclose(bt.contact_strength(x), 20.*1.e-7)
    
    class fake_rng2(object):
        def random(self):
            return 0.75
            
    class broom_tremor3(broom_tremor):
        def _init_contacts(self):
            self.contact_generators = [fake_rng(), fake_rng2()]
            
    bt = broom_tremor3(n_contacts=2, a_min=a_min, a_max=a_max, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    contact2 = contact_strength_distribution(0.75, a_min, a_max)
    
    assert x < contact2
    
    assert_allclose(bt.contact_strength(x), 20.*(1.e-7 + x))
    
    bt = broom_tremor(n_contacts=2, a_min=a_min, a_max=a_max, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    with pytest.raises(AssertionError):
        bt.contact_strength(-1.)

def test_check_params():
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=3.e2)
    
    assert_allclose(bt._check_params([2., 2.]), (2., 2.))
    
    with pytest.raises(AssertionError):
        bt._check_params([-1., 2.])

def test_broom_tremor_call():
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=0., m=3.e-3, v0=1.e-9, sigma_d=0., k=0.)

    assert_allclose(bt(0., [0., 1.]), [1., 0.])
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=0., m=3.e-3, v0=1.e-9, sigma_d=0., k=1.)
    
    assert_allclose(bt(0., [0., 0.]), [0., 0.])
    assert_allclose(bt(1., [0., 0.]), [0., 1.e-9/3.e-3])
    assert_allclose(bt(1., [1.e-10, 0.]), [0., 1.*(1.e-9*1.-1.e-10)/3.e-3])
    
    class fake_rng(object):
        def random(self):
            return 0.5
            
    class broom_tremor2(broom_tremor):
        def _init_contacts(self):
            self.contact_generators = [fake_rng()]*self.n_contacts

    a_min=1.e-6
    a_max=1.e-5
    x = 1.e-7

    contact = contact_strength_distribution(0.5, a_min, a_max)
    
    x = contact + 1.e-7
    
    bt = broom_tremor2(n_contacts=1, a_min=a_min, a_max=a_max, gamma=20., m=3.e-3, v0=1.e-9, sigma_d=1.e-1, k=0.)
    
    assert_allclose(bt(0., [x, 0.]), [0., -20.*1.e-7/3.e-3])
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=0., m=3.e-3, v0=1.e-9, sigma_d=1., k=0.)
    
    assert_allclose(bt(0., [0., 0.]), [0., 0.])
    assert_allclose(bt(0., [0., 1.e-9]), [1.e-9, -np.log((1.e-9 + 1.e-9)/1.e-9)/3.e-3])
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=0., m=3.e-3, v0=1.e-9, sigma_d=1., k=0.)
    
    with pytest.raises(AssertionError):
        bt(-1., [0., 0.])
    with pytest.raises(AssertionError):
        bt(0., [-1., 0.])
    
    
def test_broom_tremor_jac():
    
    bt = broom_tremor(n_contacts=2, a_min=1.e-6, a_max=1.e-6, gamma=10., m=3.e-3, v0=1.e-9, sigma_d=1., k=3.)

    dx = 1.e-9
    dv = 1.e-13
    t = 1.e3
    x = 1.e-7
    v = 1.e-5
    
    dydx = (bt(t, [x + dx, v]) - bt(t, [x, v]))/dx
    assert_allclose(dydx[0], bt.jac(t, [x, v])[0,0])
    assert_allclose(dydx[1], bt.jac(t, [x, v])[1,0])
    
    dydv = (bt(t, [x, v + dv]) - bt(t, [x, v]))/dv
    assert_allclose(dydv[0], bt.jac(t, [x, v])[0,1])
    assert_allclose(dydv[1], bt.jac(t, [x, v])[1,1])
    
    with pytest.raises(AssertionError):
        bt.jac(-1., [0., 0.])
    with pytest.raises(AssertionError):
        bt.jac(0., [-1., 0.])